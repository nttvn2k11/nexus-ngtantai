//! Nexus-style Causal Transformer with RMSNorm, GQA, and SwiGLU MLP.
//! Implements full forward pass and analytic backward pass with zero-allocation reuse.

use crate::config::ModelConfig;
use crate::rng::Rng;
use crate::tensor::{
    cross_entropy_loss_and_grad, matmul_ab_t, matmul_add, matmul_at_b_add, rms_norm_backward,
    rms_norm_forward, silu, silu_grad, softmax_inplace, Tensor,
};
use rayon::prelude::*;

pub struct LayerWeights {
    pub attn_norm: Vec<f32>,
    pub wq: Tensor, // (q_dim, hidden)
    pub wk: Tensor, // (kv_dim, hidden)
    pub wv: Tensor, // (kv_dim, hidden)
    pub wo: Tensor, // (hidden, q_dim)
    pub ffn_norm: Vec<f32>,
    pub w_gate: Tensor, // (inter, hidden)
    pub w_up: Tensor,   // (inter, hidden)
    pub w_down: Tensor, // (hidden, inter)
}

pub struct LayerGrads {
    pub attn_norm: Vec<f32>,
    pub wq: Tensor,
    pub wk: Tensor,
    pub wv: Tensor,
    pub wo: Tensor,
    pub ffn_norm: Vec<f32>,
    pub w_gate: Tensor,
    pub w_up: Tensor,
    pub w_down: Tensor,
}

impl LayerGrads {
    pub fn zeros(cfg: &ModelConfig) -> Self {
        let h = cfg.hidden_size;
        let q = cfg.num_heads * cfg.head_dim;
        let kv = cfg.num_kv_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        Self {
            attn_norm: vec![0.0; h],
            wq: Tensor::zeros(q, h),
            wk: Tensor::zeros(kv, h),
            wv: Tensor::zeros(kv, h),
            wo: Tensor::zeros(h, q),
            ffn_norm: vec![0.0; h],
            w_gate: Tensor::zeros(inter, h),
            w_up: Tensor::zeros(inter, h),
            w_down: Tensor::zeros(h, inter),
        }
    }

    pub fn zero_out(&mut self) {
        self.attn_norm.fill(0.0);
        self.wq.fill_zero();
        self.wk.fill_zero();
        self.wv.fill_zero();
        self.wo.fill_zero();
        self.ffn_norm.fill(0.0);
        self.w_gate.fill_zero();
        self.w_up.fill_zero();
        self.w_down.fill_zero();
    }
}

pub struct NexusModel {
    pub cfg: ModelConfig,
    pub tok_embed: Tensor, // (vocab, hidden)
    pub layers: Vec<LayerWeights>,
    pub final_norm: Vec<f32>,
    pub lm_head: Tensor, // (vocab, hidden)
}

pub struct ModelGrads {
    pub tok_embed: Tensor,
    pub layers: Vec<LayerGrads>,
    pub final_norm: Vec<f32>,
    pub lm_head: Tensor,
}

impl ModelGrads {
    pub fn zeros(cfg: &ModelConfig) -> Self {
        Self {
            tok_embed: Tensor::zeros(cfg.vocab_size, cfg.hidden_size),
            layers: (0..cfg.num_layers).map(|_| LayerGrads::zeros(cfg)).collect(),
            final_norm: vec![0.0; cfg.hidden_size],
            lm_head: Tensor::zeros(cfg.vocab_size, cfg.hidden_size),
        }
    }

    pub fn zero_out(&mut self) {
        self.tok_embed.fill_zero();
        for l in &mut self.layers {
            l.zero_out();
        }
        self.final_norm.fill(0.0);
        self.lm_head.fill_zero();
    }

    pub fn l2_norm(&self) -> f32 {
        let mut s = self.tok_embed.l2_norm_sq()
            + self.lm_head.l2_norm_sq()
            + self.final_norm.iter().map(|v| v * v).sum::<f32>();
        let layers_sq: f32 = self
            .layers
            .par_iter()
            .map(|l| {
                l.attn_norm.iter().map(|v| v * v).sum::<f32>()
                    + l.wq.l2_norm_sq()
                    + l.wk.l2_norm_sq()
                    + l.wv.l2_norm_sq()
                    + l.wo.l2_norm_sq()
                    + l.ffn_norm.iter().map(|v| v * v).sum::<f32>()
                    + l.w_gate.l2_norm_sq()
                    + l.w_up.l2_norm_sq()
                    + l.w_down.l2_norm_sq()
            })
            .sum();
        s += layers_sq;
        s.sqrt()
    }

    pub fn scale(&mut self, factor: f32) {
        self.tok_embed.scale_inplace(factor);
        self.lm_head.scale_inplace(factor);
        for v in &mut self.final_norm {
            *v *= factor;
        }
        self.layers.par_iter_mut().for_each(|l| {
            for v in &mut l.attn_norm {
                *v *= factor;
            }
            l.wq.scale_inplace(factor);
            l.wk.scale_inplace(factor);
            l.wv.scale_inplace(factor);
            l.wo.scale_inplace(factor);
            for v in &mut l.ffn_norm {
                *v *= factor;
            }
            l.w_gate.scale_inplace(factor);
            l.w_up.scale_inplace(factor);
            l.w_down.scale_inplace(factor);
        });
    }
}

struct LayerCache {
    x_in: Tensor,
    x_norm1: Tensor,
    rms_inv1: Vec<f32>,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attn_probs: Vec<f32>, // (num_heads * seq * seq)
    attn_out: Tensor,
    x_mid: Tensor,
    x_norm2: Tensor,
    rms_inv2: Vec<f32>,
    gate: Tensor,
    up: Tensor,
    swiglu: Tensor,
}

pub struct RunCache {
    seq_len: usize,
    x_embed: Tensor,
    x_final: Tensor,
    x_final_norm: Tensor,
    rms_inv_final: Vec<f32>,
    logits: Tensor,
    dlogits: Tensor,
    layers: Vec<LayerCache>,
    // Pre-allocated scratch buffers (zero heap allocation per train_step)
    proj_buf: Tensor,
    dx_final_norm: Tensor,
    dx: Tensor,
    d_swiglu: Tensor,
    d_gate: Tensor,
    d_up: Tensor,
    dx_norm2: Tensor,
    dx_mid: Tensor,
    d_attn_out: Tensor,
    dq: Tensor,
    dk: Tensor,
    dv: Tensor,
    dx_norm1: Tensor,
    dx_in: Tensor,
    d_probs: Vec<f32>,
}

impl RunCache {
    pub fn new(cfg: &ModelConfig, seq_len: usize) -> Self {
        let h = cfg.hidden_size;
        let q = cfg.num_heads * cfg.head_dim;
        let kv = cfg.num_kv_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let layers = (0..cfg.num_layers)
            .map(|_| LayerCache {
                x_in: Tensor::zeros(seq_len, h),
                x_norm1: Tensor::zeros(seq_len, h),
                rms_inv1: vec![0.0; seq_len],
                q: Tensor::zeros(seq_len, q),
                k: Tensor::zeros(seq_len, kv),
                v: Tensor::zeros(seq_len, kv),
                attn_probs: vec![0.0; cfg.num_heads * seq_len * seq_len],
                attn_out: Tensor::zeros(seq_len, q),
                x_mid: Tensor::zeros(seq_len, h),
                x_norm2: Tensor::zeros(seq_len, h),
                rms_inv2: vec![0.0; seq_len],
                gate: Tensor::zeros(seq_len, inter),
                up: Tensor::zeros(seq_len, inter),
                swiglu: Tensor::zeros(seq_len, inter),
            })
            .collect();
        Self {
            seq_len,
            x_embed: Tensor::zeros(seq_len, h),
            x_final: Tensor::zeros(seq_len, h),
            x_final_norm: Tensor::zeros(seq_len, h),
            rms_inv_final: vec![0.0; seq_len],
            logits: Tensor::zeros(seq_len, cfg.vocab_size),
            dlogits: Tensor::zeros(seq_len, cfg.vocab_size),
            layers,
            proj_buf: Tensor::zeros(seq_len, h),
            dx_final_norm: Tensor::zeros(seq_len, h),
            dx: Tensor::zeros(seq_len, h),
            d_swiglu: Tensor::zeros(seq_len, inter),
            d_gate: Tensor::zeros(seq_len, inter),
            d_up: Tensor::zeros(seq_len, inter),
            dx_norm2: Tensor::zeros(seq_len, h),
            dx_mid: Tensor::zeros(seq_len, h),
            d_attn_out: Tensor::zeros(seq_len, q),
            dq: Tensor::zeros(seq_len, q),
            dk: Tensor::zeros(seq_len, kv),
            dv: Tensor::zeros(seq_len, kv),
            dx_norm1: Tensor::zeros(seq_len, h),
            dx_in: Tensor::zeros(seq_len, h),
            d_probs: vec![0.0; seq_len],
        }
    }
}

impl NexusModel {
    pub fn init(cfg: ModelConfig, rng: &mut Rng) -> Self {
        let h = cfg.hidden_size;
        let q = cfg.num_heads * cfg.head_dim;
        let kv = cfg.num_kv_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let std = 0.02;
        let residual_std = std / ((2.0 * cfg.num_layers as f32).sqrt());

        let tok_embed = Tensor::randn(cfg.vocab_size, h, std, rng);
        let lm_head = Tensor::randn(cfg.vocab_size, h, std, rng);
        let layers = (0..cfg.num_layers)
            .map(|_| LayerWeights {
                attn_norm: vec![1.0; h],
                wq: Tensor::randn(q, h, std, rng),
                wk: Tensor::randn(kv, h, std, rng),
                wv: Tensor::randn(kv, h, std, rng),
                wo: Tensor::randn(h, q, residual_std, rng),
                ffn_norm: vec![1.0; h],
                w_gate: Tensor::randn(inter, h, std, rng),
                w_up: Tensor::randn(inter, h, std, rng),
                w_down: Tensor::randn(h, inter, residual_std, rng),
            })
            .collect();

        Self {
            final_norm: vec![1.0; h],
            cfg,
            tok_embed,
            layers,
            lm_head,
        }
    }

    /// Forward + backward pass for a single sequence. Returns mean cross-entropy loss.
    pub fn forward_backward(
        &self,
        tokens: &[usize],
        targets: &[usize],
        cache: &mut RunCache,
        grads: &mut ModelGrads,
    ) -> f32 {
        let s = tokens.len();
        debug_assert_eq!(s, cache.seq_len);
        debug_assert_eq!(s, targets.len());

        let h = self.cfg.hidden_size;
        let nh = self.cfg.num_heads;
        let nkv = self.cfg.num_kv_heads;
        let hd = self.cfg.head_dim;
        let group_size = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();

        // 1. Token embedding lookup
        for (t, &tok) in tokens.iter().enumerate() {
            cache.x_embed.row_mut(t).copy_from_slice(self.tok_embed.row(tok));
        }

        // 2. Forward through layers
        let proj_buf = &mut cache.proj_buf;
        for (li, layer) in self.layers.iter().enumerate() {
            let lc = &mut cache.layers[li];
            if li == 0 {
                lc.x_in.data.copy_from_slice(&cache.x_embed.data);
            } else {
                // Already copied from previous layer's output into lc.x_in
            }

            // Attention RMSNorm
            rms_norm_forward(
                &lc.x_in,
                &layer.attn_norm,
                self.cfg.rms_norm_eps,
                &mut lc.x_norm1,
                &mut lc.rms_inv1,
            );

            // Q, K, V projections
            matmul_ab_t(&lc.x_norm1, &layer.wq, &mut lc.q);
            matmul_ab_t(&lc.x_norm1, &layer.wk, &mut lc.k);
            matmul_ab_t(&lc.x_norm1, &layer.wv, &mut lc.v);

            // Causal GQA attention
            lc.attn_out.fill_zero();
            for head in 0..nh {
                let kvh = head / group_size;
                let q_off = head * hd;
                let kv_off = kvh * hd;
                for t in 0..s {
                    let q_vec = &lc.q.row(t)[q_off..q_off + hd];
                    let p_row_off = (head * s + t) * s;
                    let scores = &mut lc.attn_probs[p_row_off..p_row_off + t + 1];
                    for u in 0..=t {
                        let k_vec = &lc.k.row(u)[kv_off..kv_off + hd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += q_vec[d] * k_vec[d];
                        }
                        scores[u] = dot * scale;
                    }
                    softmax_inplace(scores);
                    // Zero out future positions
                    for u in (t + 1)..s {
                        lc.attn_probs[p_row_off + u] = 0.0;
                    }
                    // Weighted sum of V
                    let out_vec = &mut lc.attn_out.row_mut(t)[q_off..q_off + hd];
                    for u in 0..=t {
                        let p = lc.attn_probs[p_row_off + u];
                        let v_vec = &lc.v.row(u)[kv_off..kv_off + hd];
                        for d in 0..hd {
                            out_vec[d] += p * v_vec[d];
                        }
                    }
                }
            }

            // Output projection + residual
            matmul_ab_t(&lc.attn_out, &layer.wo, proj_buf);
            lc.x_mid.data.copy_from_slice(&lc.x_in.data);
            lc.x_mid.add_inplace(&proj_buf);

            // FFN RMSNorm
            rms_norm_forward(
                &lc.x_mid,
                &layer.ffn_norm,
                self.cfg.rms_norm_eps,
                &mut lc.x_norm2,
                &mut lc.rms_inv2,
            );

            // SwiGLU MLP
            matmul_ab_t(&lc.x_norm2, &layer.w_gate, &mut lc.gate);
            matmul_ab_t(&lc.x_norm2, &layer.w_up, &mut lc.up);
            for i in 0..lc.swiglu.data.len() {
                lc.swiglu.data[i] = silu(lc.gate.data[i]) * lc.up.data[i];
            }
            matmul_ab_t(&lc.swiglu, &layer.w_down, proj_buf);

            // Write residual into next layer's x_in or x_final
            if li + 1 < self.layers.len() {
                let (left, right) = cache.layers.split_at_mut(li + 1);
                let next_x = &mut right[0].x_in;
                next_x.data.copy_from_slice(&left[li].x_mid.data);
                next_x.add_inplace(&proj_buf);
            } else {
                cache.x_final.data.copy_from_slice(&cache.layers[li].x_mid.data);
                cache.x_final.add_inplace(&proj_buf);
            }
        }

        // 3. Final RMSNorm & LM head
        rms_norm_forward(
            &cache.x_final,
            &self.final_norm,
            self.cfg.rms_norm_eps,
            &mut cache.x_final_norm,
            &mut cache.rms_inv_final,
        );
        matmul_ab_t(&cache.x_final_norm, &self.lm_head, &mut cache.logits);

        // 4. Cross-entropy loss and gradient
        let loss = cross_entropy_loss_and_grad(&cache.logits, targets, &mut cache.dlogits);

        // 5. Backward: LM head & final norm
        matmul_at_b_add(&cache.dlogits, &cache.x_final_norm, &mut grads.lm_head);
        cache.dx_final_norm.fill_zero();
        matmul_add(&cache.dlogits, &self.lm_head, &mut cache.dx_final_norm);

        cache.dx.fill_zero();
        rms_norm_backward(
            &cache.x_final,
            &self.final_norm,
            &cache.rms_inv_final,
            &cache.dx_final_norm,
            &mut cache.dx,
            &mut grads.final_norm,
        );

        // 6. Backward through layers in reverse
        let dx = &mut cache.dx;
        let d_swiglu = &mut cache.d_swiglu;
        let d_gate = &mut cache.d_gate;
        let d_up = &mut cache.d_up;
        let dx_norm2 = &mut cache.dx_norm2;
        let dx_mid = &mut cache.dx_mid;
        let d_attn_out = &mut cache.d_attn_out;
        let dq = &mut cache.dq;
        let dk = &mut cache.dk;
        let dv = &mut cache.dv;
        let dx_norm1 = &mut cache.dx_norm1;
        let dx_in = &mut cache.dx_in;
        let d_probs = &mut cache.d_probs;

        for li in (0..self.layers.len()).rev() {
            let layer = &self.layers[li];
            let lg = &mut grads.layers[li];
            let lc = &cache.layers[li];

            // Residual split: x_out = x_mid + down_proj
            dx_mid.data.copy_from_slice(&dx.data);
            matmul_at_b_add(&dx, &lc.swiglu, &mut lg.w_down);
            d_swiglu.fill_zero();
            matmul_add(&dx, &layer.w_down, d_swiglu);

            // SwiGLU backward
            for i in 0..d_swiglu.data.len() {
                let g = lc.gate.data[i];
                let u = lc.up.data[i];
                let ds = d_swiglu.data[i];
                d_up.data[i] = ds * silu(g);
                d_gate.data[i] = ds * u * silu_grad(g);
            }
            matmul_at_b_add(&d_gate, &lc.x_norm2, &mut lg.w_gate);
            matmul_at_b_add(&d_up, &lc.x_norm2, &mut lg.w_up);

            dx_norm2.fill_zero();
            matmul_add(&d_gate, &layer.w_gate, dx_norm2);
            matmul_add(&d_up, &layer.w_up, dx_norm2);

            // FFN RMSNorm backward into dx_mid
            rms_norm_backward(
                &lc.x_mid,
                &layer.ffn_norm,
                &lc.rms_inv2,
                dx_norm2,
                dx_mid,
                &mut lg.ffn_norm,
            );

            // Residual split: x_mid = x_in + wo_proj
            dx_in.data.copy_from_slice(&dx_mid.data);
            matmul_at_b_add(&dx_mid, &lc.attn_out, &mut lg.wo);
            d_attn_out.fill_zero();
            matmul_add(&dx_mid, &layer.wo, d_attn_out);

            // Causal GQA attention backward
            dq.fill_zero();
            dk.fill_zero();
            dv.fill_zero();
            for head in 0..nh {
                let kvh = head / group_size;
                let q_off = head * hd;
                let kv_off = kvh * hd;
                for t in 0..s {
                    let dout_vec = &d_attn_out.row(t)[q_off..q_off + hd];
                    let p_row_off = (head * s + t) * s;
                    let mut dot_p_dp = 0.0f32;
                    for u in 0..=t {
                        let p = lc.attn_probs[p_row_off + u];
                        let v_vec = &lc.v.row(u)[kv_off..kv_off + hd];
                        let mut dp = 0.0f32;
                        let dv_vec = &mut dv.row_mut(u)[kv_off..kv_off + hd];
                        for d in 0..hd {
                            dp += dout_vec[d] * v_vec[d];
                            dv_vec[d] += p * dout_vec[d];
                        }
                        d_probs[u] = dp;
                        dot_p_dp += p * dp;
                    }
                    let q_vec = &lc.q.row(t)[q_off..q_off + hd];
                    let dq_vec = &mut dq.row_mut(t)[q_off..q_off + hd];
                    for u in 0..=t {
                        let p = lc.attn_probs[p_row_off + u];
                        let ds = p * (d_probs[u] - dot_p_dp) * scale;
                        let k_vec = &lc.k.row(u)[kv_off..kv_off + hd];
                        let dk_vec = &mut dk.row_mut(u)[kv_off..kv_off + hd];
                        for d in 0..hd {
                            dq_vec[d] += ds * k_vec[d];
                            dk_vec[d] += ds * q_vec[d];
                        }
                    }
                }
            }

            // Q, K, V projection backwards
            matmul_at_b_add(&dq, &lc.x_norm1, &mut lg.wq);
            matmul_at_b_add(&dk, &lc.x_norm1, &mut lg.wk);
            matmul_at_b_add(&dv, &lc.x_norm1, &mut lg.wv);
            dx_norm1.fill_zero();
            matmul_add(&dq, &layer.wq, dx_norm1);
            matmul_add(&dk, &layer.wk, dx_norm1);
            matmul_add(&dv, &layer.wv, dx_norm1);

            // Attention RMSNorm backward into dx_in
            rms_norm_backward(
                &lc.x_in,
                &layer.attn_norm,
                &lc.rms_inv1,
                dx_norm1,
                dx_in,
                &mut lg.attn_norm,
            );

            dx.data.copy_from_slice(&dx_in.data);
        }

        // 7. Token embedding backward
        for (t, &tok) in tokens.iter().enumerate() {
            let src = dx.row(t);
            let dst = grads.tok_embed.row_mut(tok);
            for c in 0..h {
                dst[c] += src[c];
            }
        }

        loss
    }
}
