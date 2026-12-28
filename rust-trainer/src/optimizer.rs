//! AdamW optimizer with bias correction, decoupled weight decay, and cosine LR schedule.

use crate::config::{ModelConfig, TrainConfig};
use crate::model::{ModelGrads, NexusModel};
use rayon::prelude::*;
use std::f32::consts::PI;

struct MomentPair {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl MomentPair {
    fn zeros(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    fn step(
        &mut self,
        param: &mut [f32],
        grad: &[f32],
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        bc1_inv: f32,
        bc2_inv: f32,
    ) {
        let one_minus_b1 = 1.0 - beta1;
        let one_minus_b2 = 1.0 - beta2;
        let decay = 1.0 - lr * weight_decay;

        for i in 0..param.len() {
            let g = grad[i];
            let m = beta1 * self.m[i] + one_minus_b1 * g;
            let v = beta2 * self.v[i] + one_minus_b2 * g * g;
            self.m[i] = m;
            self.v[i] = v;
            let m_hat = m * bc1_inv;
            let v_hat = v * bc2_inv;
            param[i] = param[i] * decay - lr * m_hat / (v_hat.sqrt() + eps);
        }
    }
}

struct LayerMoments {
    attn_norm: MomentPair,
    wq: MomentPair,
    wk: MomentPair,
    wv: MomentPair,
    wo: MomentPair,
    ffn_norm: MomentPair,
    w_gate: MomentPair,
    w_up: MomentPair,
    w_down: MomentPair,
}

pub struct AdamW {
    step_count: usize,
    tok_embed: MomentPair,
    layers: Vec<LayerMoments>,
    final_norm: MomentPair,
    lm_head: MomentPair,
}

impl AdamW {
    pub fn new(cfg: &ModelConfig) -> Self {
        let h = cfg.hidden_size;
        let q = cfg.num_heads * cfg.head_dim;
        let kv = cfg.num_kv_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let layers = (0..cfg.num_layers)
            .map(|_| LayerMoments {
                attn_norm: MomentPair::zeros(h),
                wq: MomentPair::zeros(q * h),
                wk: MomentPair::zeros(kv * h),
                wv: MomentPair::zeros(kv * h),
                wo: MomentPair::zeros(h * q),
                ffn_norm: MomentPair::zeros(h),
                w_gate: MomentPair::zeros(inter * h),
                w_up: MomentPair::zeros(inter * h),
                w_down: MomentPair::zeros(h * inter),
            })
            .collect();
        Self {
            step_count: 0,
            tok_embed: MomentPair::zeros(cfg.vocab_size * h),
            layers,
            final_norm: MomentPair::zeros(h),
            lm_head: MomentPair::zeros(cfg.vocab_size * h),
        }
    }

    pub fn step(&mut self, model: &mut NexusModel, grads: &ModelGrads, cfg: &TrainConfig, lr: f32) {
        self.step_count += 1;
        let t = self.step_count as i32;
        let bc1_inv = 1.0 / (1.0 - cfg.beta1.powi(t));
        let bc2_inv = 1.0 / (1.0 - cfg.beta2.powi(t));
        let b1 = cfg.beta1;
        let b2 = cfg.beta2;
        let eps = cfg.eps;
        let wd = cfg.weight_decay;

        self.tok_embed
            .step(&mut model.tok_embed.data, &grads.tok_embed.data, lr, b1, b2, eps, wd, bc1_inv, bc2_inv);
        self.lm_head
            .step(&mut model.lm_head.data, &grads.lm_head.data, lr, b1, b2, eps, wd, bc1_inv, bc2_inv);
        self.final_norm
            .step(&mut model.final_norm, &grads.final_norm, lr, b1, b2, eps, 0.0, bc1_inv, bc2_inv);

        model
            .layers
            .par_iter_mut()
            .zip(grads.layers.par_iter())
            .zip(self.layers.par_iter_mut())
            .for_each(|((layer, lg), lm)| {
                lm.attn_norm
                    .step(&mut layer.attn_norm, &lg.attn_norm, lr, b1, b2, eps, 0.0, bc1_inv, bc2_inv);
                lm.wq.step(&mut layer.wq.data, &lg.wq.data, lr, b1, b2, eps, wd, bc1_inv, bc2_inv);
                lm.wk.step(&mut layer.wk.data, &lg.wk.data, lr, b1, b2, eps, wd, bc1_inv, bc2_inv);
                lm.wv.step(&mut layer.wv.data, &lg.wv.data, lr, b1, b2, eps, wd, bc1_inv, bc2_inv);
                lm.wo.step(&mut layer.wo.data, &lg.wo.data, lr, b1, b2, eps, wd, bc1_inv, bc2_inv);
                lm.ffn_norm
                    .step(&mut layer.ffn_norm, &lg.ffn_norm, lr, b1, b2, eps, 0.0, bc1_inv, bc2_inv);
                lm.w_gate
                    .step(&mut layer.w_gate.data, &lg.w_gate.data, lr, b1, b2, eps, wd, bc1_inv, bc2_inv);
                lm.w_up
                    .step(&mut layer.w_up.data, &lg.w_up.data, lr, b1, b2, eps, wd, bc1_inv, bc2_inv);
                lm.w_down
                    .step(&mut layer.w_down.data, &lg.w_down.data, lr, b1, b2, eps, wd, bc1_inv, bc2_inv);
            });
    }
}

/// Linear warmup followed by cosine decay learning rate schedule.
pub fn cosine_lr(step: usize, cfg: &TrainConfig) -> f32 {
    if step < cfg.warmup_steps && cfg.warmup_steps > 0 {
        return cfg.learning_rate * (step + 1) as f32 / cfg.warmup_steps as f32;
    }
    if step >= cfg.total_steps {
        return cfg.min_lr;
    }
    let progress = (step - cfg.warmup_steps) as f32
        / (cfg.total_steps.saturating_sub(cfg.warmup_steps)).max(1) as f32;
    let cosine = 0.5 * (1.0 + (PI * progress).cos());
    cfg.min_lr + (cfg.learning_rate - cfg.min_lr) * cosine
}
