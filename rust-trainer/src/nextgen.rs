//! NextGen architecture (clean-slate design, independent of legacy Nexus layers):
//! Hybrid SSM/Gated-Linear + Sparse GQA with Attention Lens + SwiGLU + QK-Norm.

use crate::attention_lens::AttentionLens;

#[derive(Clone, Debug)]
pub struct NextGenConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub max_ctx: usize,
    /// Every `attn_every` layers uses full GQA + Attention Lens; others use fast linear/SSM gating.
    pub attn_every: usize,
    pub use_qk_norm: bool,
    pub use_mtp_head: bool,
}

impl NextGenConfig {
    #[inline]
    pub fn is_attention_layer(&self, layer_idx: usize) -> bool {
        self.attn_every > 0 && (layer_idx + 1) % self.attn_every == 0
    }

    pub fn attention_layer_count(&self) -> usize {
        (0..self.n_layers)
            .filter(|&i| self.is_attention_layer(i))
            .count()
    }
}

pub struct NextGenBlockSpec {
    pub layer_idx: usize,
    pub is_attn: bool,
    pub lens: Option<AttentionLens>,
}

impl NextGenBlockSpec {
    pub fn build_stack(cfg: &NextGenConfig) -> Vec<Self> {
        (0..cfg.n_layers)
            .map(|i| {
                let is_attn = cfg.is_attention_layer(i);
                Self {
                    layer_idx: i,
                    is_attn,
                    lens: if is_attn {
                        Some(AttentionLens::new(cfg.n_heads))
                    } else {
                        None
                    },
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nextgen_hybrid_stack() {
        let cfg = NextGenConfig {
            vocab_size: 256,
            d_model: 64,
            n_layers: 12,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            d_ff: 128,
            max_ctx: 256,
            attn_every: 3,
            use_qk_norm: true,
            use_mtp_head: true,
        };
        let stack = NextGenBlockSpec::build_stack(&cfg);
        assert_eq!(stack.len(), 12);
        assert_eq!(cfg.attention_layer_count(), 4);
        assert!(stack[2].is_attn && stack[2].lens.is_some());
        assert!(!stack[0].is_attn && stack[0].lens.is_none());
    }
}
