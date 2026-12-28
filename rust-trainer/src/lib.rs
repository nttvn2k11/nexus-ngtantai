//! nexus-rust-trainer: fast, pure-Rust training framework for Nexus causal Transformers.

pub mod attention_lens;
pub mod backends;
pub mod checkpoint;
pub mod config;
pub mod dataset;
pub mod model;
pub mod nextgen;
pub mod optimizer;
pub mod rng;
pub mod tensor;
pub mod trainer;

pub use config::{ModelConfig, TrainConfig};
pub use model::NexusModel;
pub use trainer::{StepMetrics, Trainer};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{cross_entropy_loss_and_grad, matmul_ab_t, rms_norm_forward, Tensor};

    #[test]
    fn test_matmul_ab_t_correctness() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3);
        let b = Tensor::from_vec(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], 2, 3);
        let mut c = Tensor::zeros(2, 2);
        matmul_ab_t(&a, &b, &mut c);
        assert!((c.data[0] - 50.0).abs() < 1e-5);
        assert!((c.data[1] - 68.0).abs() < 1e-5);
        assert!((c.data[2] - 122.0).abs() < 1e-5);
        assert!((c.data[3] - 167.0).abs() < 1e-5);
    }

    #[test]
    fn test_rms_norm_forward() {
        let x = Tensor::from_vec(vec![3.0, 4.0], 1, 2);
        let w = vec![1.0, 1.0];
        let mut out = Tensor::zeros(1, 2);
        let mut inv = vec![0.0; 1];
        rms_norm_forward(&x, &w, 1e-6, &mut out, &mut inv);
        let rms = ((9.0f32 + 16.0) / 2.0).sqrt();
        assert!((out.data[0] - 3.0 / rms).abs() < 1e-4);
        assert!((out.data[1] - 4.0 / rms).abs() < 1e-4);
    }

    #[test]
    fn test_cross_entropy_loss_decreases() {
        let logits = Tensor::from_vec(vec![0.1, 0.2, 2.0, 0.1], 1, 4);
        let mut dlogits = Tensor::zeros(1, 4);
        let loss_good = cross_entropy_loss_and_grad(&logits, &[2], &mut dlogits);
        let loss_bad = cross_entropy_loss_and_grad(&logits, &[0], &mut dlogits);
        assert!(loss_good < loss_bad);
    }

    #[test]
    fn test_trainer_overfits_single_sequence() {
        let mcfg = ModelConfig {
            vocab_size: 32,
            hidden_size: 16,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 8,
            intermediate_size: 32,
            max_seq_len: 16,
            rms_norm_eps: 1e-5,
        };
        let tcfg = TrainConfig {
            learning_rate: 1e-2,
            min_lr: 1e-3,
            total_steps: 40,
            warmup_steps: 2,
            seq_len: 8,
            ..TrainConfig::default()
        };
        let mut trainer = Trainer::new(mcfg, tcfg);
        let tokens = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let targets = vec![2, 3, 4, 5, 6, 7, 8, 9];
        let first = trainer.train_step(0, &tokens, &targets);
        let mut last = first.loss;
        for step in 1..40 {
            last = trainer.train_step(step, &tokens, &targets).loss;
        }
        assert!(
            last < first.loss * 0.5,
            "expected loss to drop significantly: start={}, end={}",
            first.loss,
            last
        );
    }
}
