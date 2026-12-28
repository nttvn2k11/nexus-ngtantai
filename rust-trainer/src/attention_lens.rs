//! Learnable Attention Lens temperature scaling for sharper long-context focus.

#[derive(Clone, Debug)]
pub struct AttentionLens {
    /// Per-head learnable logit temperature (softplus-mapped to keep strictly positive).
    pub raw_temp: Vec<f32>,
}

impl AttentionLens {
    pub fn new(num_heads: usize) -> Self {
        // softplus(0.5413) ≈ 1.0 so initial effective temperature is ~1.0.
        Self {
            raw_temp: vec![0.5413_f32; num_heads],
        }
    }

    #[inline]
    pub fn effective_scale(&self, head: usize, head_dim: usize) -> f32 {
        self.effective_scale_with_base(head, 1.0 / (head_dim as f32).sqrt())
    }

    #[inline]
    pub fn effective_scale_with_base(&self, head: usize, inv_sqrt_d: f32) -> f32 {
        let x = self.raw_temp[head];
        let temp = if x > 20.0 { x } else { x.exp().ln_1p() }.max(1e-3);
        inv_sqrt_d * temp
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_attention_lens_initial_scale() {
        let lens = AttentionLens::new(4);
        let expected = 1.0 / (64.0_f32).sqrt();
        let actual = lens.effective_scale(0, 64);
        assert!((actual - expected).abs() < 1e-3);
    }
}
