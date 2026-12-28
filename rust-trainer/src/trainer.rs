//! High-level trainer managing the loop, gradient clipping, and throughput metrics.

use crate::config::{ModelConfig, TrainConfig};
use crate::model::{ModelGrads, NexusModel, RunCache};
use crate::optimizer::{cosine_lr, AdamW};
use crate::rng::Rng;
use std::time::Instant;

pub struct StepMetrics {
    pub step: usize,
    pub loss: f32,
    pub lr: f32,
    pub grad_norm: f32,
    pub tokens_per_sec: f64,
}

pub struct Trainer {
    pub model: NexusModel,
    pub optimizer: AdamW,
    pub cache: RunCache,
    pub grads: ModelGrads,
    pub train_cfg: TrainConfig,
}

impl Trainer {
    pub fn new(model_cfg: ModelConfig, train_cfg: TrainConfig) -> Self {
        let mut rng = Rng::new(train_cfg.seed);
        let model = NexusModel::init(model_cfg.clone(), &mut rng);
        let optimizer = AdamW::new(&model_cfg);
        let cache = RunCache::new(&model_cfg, train_cfg.seq_len);
        let grads = ModelGrads::zeros(&model_cfg);
        Self {
            model,
            optimizer,
            cache,
            grads,
            train_cfg,
        }
    }

    pub fn train_step(&mut self, step: usize, tokens: &[usize], targets: &[usize]) -> StepMetrics {
        let t0 = Instant::now();
        self.grads.zero_out();

        let loss = self
            .model
            .forward_backward(tokens, targets, &mut self.cache, &mut self.grads);

        let mut grad_norm = self.grads.l2_norm();
        if self.train_cfg.grad_clip > 0.0 && grad_norm > self.train_cfg.grad_clip {
            let scale = self.train_cfg.grad_clip / (grad_norm + 1e-6);
            self.grads.scale(scale);
            grad_norm = self.train_cfg.grad_clip;
        }

        let lr = cosine_lr(step, &self.train_cfg);
        self.optimizer.step(&mut self.model, &self.grads, &self.train_cfg, lr);

        let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
        StepMetrics {
            step,
            loss,
            lr,
            grad_norm,
            tokens_per_sec: tokens.len() as f64 / elapsed,
        }
    }
}
