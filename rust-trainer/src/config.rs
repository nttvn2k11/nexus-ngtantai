//! Model and training configuration structs.

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: f32,
}

impl ModelConfig {
    pub fn tiny() -> Self {
        Self {
            vocab_size: 256,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            intermediate_size: 128,
            max_seq_len: 128,
            rms_norm_eps: 1e-5,
        }
    }

    pub fn small() -> Self {
        Self {
            vocab_size: 1024,
            hidden_size: 128,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            intermediate_size: 384,
            max_seq_len: 256,
            rms_norm_eps: 1e-5,
        }
    }

    pub fn num_parameters(&self) -> usize {
        let embed = self.vocab_size * self.hidden_size;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let attn = q_dim * self.hidden_size
            + 2 * kv_dim * self.hidden_size
            + self.hidden_size * q_dim;
        let mlp = 3 * self.intermediate_size * self.hidden_size;
        let norms = 2 * self.hidden_size;
        let layer = attn + mlp + norms;
        let final_norm = self.hidden_size;
        let lm_head = self.vocab_size * self.hidden_size;
        embed + self.num_layers * layer + final_norm + lm_head
    }
}

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub learning_rate: f32,
    pub min_lr: f32,
    pub weight_decay: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub grad_clip: f32,
    pub warmup_steps: usize,
    pub total_steps: usize,
    pub seq_len: usize,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            learning_rate: 3e-3,
            min_lr: 3e-4,
            weight_decay: 0.01,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            grad_clip: 1.0,
            warmup_steps: 5,
            total_steps: 50,
            seq_len: 32,
            seed: 42,
        }
    }
}
