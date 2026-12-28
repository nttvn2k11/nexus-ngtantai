//! Dense f32 tensor with BLAS-grade matrixmultiply::sgemm kernels and neural network ops.

use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct Tensor {
    pub data: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

impl Tensor {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            data: vec![0.0; rows * cols],
            rows,
            cols,
        }
    }

    pub fn ones(rows: usize, cols: usize) -> Self {
        Self {
            data: vec![1.0; rows * cols],
            rows,
            cols,
        }
    }

    pub fn randn(rows: usize, cols: usize, std: f32, rng: &mut Rng) -> Self {
        let n = rows * cols;
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            data.push(rng.next_normal() * std);
        }
        Self { data, rows, cols }
    }

    pub fn from_vec(data: Vec<f32>, rows: usize, cols: usize) -> Self {
        assert_eq!(data.len(), rows * cols, "shape mismatch in Tensor::from_vec");
        Self { data, rows, cols }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[f32] {
        let start = r * self.cols;
        &self.data[start..start + self.cols]
    }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f32] {
        let start = r * self.cols;
        &mut self.data[start..start + self.cols]
    }

    pub fn fill_zero(&mut self) {
        self.data.fill(0.0);
    }

    pub fn add_inplace(&mut self, other: &Tensor) {
        assert_eq!(self.data.len(), other.data.len());
        for (a, b) in self.data.iter_mut().zip(other.data.iter()) {
            *a += *b;
        }
    }

    pub fn scale_inplace(&mut self, s: f32) {
        for a in self.data.iter_mut() {
            *a *= s;
        }
    }

    pub fn l2_norm_sq(&self) -> f32 {
        self.data.iter().map(|v| v * v).sum()
    }
}

/// C = A * B^T where A is (m, k), B is (n, k), C is (m, n).
/// Uses matrixmultiply::sgemm (cache-blocked, register-tiled AVX2/FMA microkernels).
pub fn matmul_ab_t(a: &Tensor, b: &Tensor, out: &mut Tensor) {
    let m = a.rows;
    let k = a.cols;
    let n = b.rows;
    debug_assert_eq!(k, b.cols);
    debug_assert_eq!(out.rows, m);
    debug_assert_eq!(out.cols, n);

    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0,
            a.data.as_ptr(),
            k as isize,
            1,
            b.data.as_ptr(),
            1,
            k as isize,
            0.0,
            out.data.as_mut_ptr(),
            n as isize,
            1,
        );
    }
}

/// C += A * B where A is (m, k), B is (k, n), C is (m, n).
/// Used in backward passes: dX += dY * W.
pub fn matmul_add(a: &Tensor, b: &Tensor, out: &mut Tensor) {
    let m = a.rows;
    let k = a.cols;
    let n = b.cols;
    debug_assert_eq!(k, b.rows);
    debug_assert_eq!(out.rows, m);
    debug_assert_eq!(out.cols, n);

    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0,
            a.data.as_ptr(),
            k as isize,
            1,
            b.data.as_ptr(),
            n as isize,
            1,
            1.0,
            out.data.as_mut_ptr(),
            n as isize,
            1,
        );
    }
}

/// dW += dY^T * X where dY is (m, n), X is (m, k), dW is (n, k).
pub fn matmul_at_b_add(dy: &Tensor, x: &Tensor, dw: &mut Tensor) {
    let m = dy.rows;
    let n = dy.cols;
    let k = x.cols;
    debug_assert_eq!(m, x.rows);
    debug_assert_eq!(dw.rows, n);
    debug_assert_eq!(dw.cols, k);

    unsafe {
        matrixmultiply::sgemm(
            n,
            m,
            k,
            1.0,
            dy.data.as_ptr(),
            1,
            n as isize,
            x.data.as_ptr(),
            k as isize,
            1,
            1.0,
            dw.data.as_mut_ptr(),
            k as isize,
            1,
        );
    }
}

/// RMSNorm forward: y[r, c] = x[r, c] * rms_inv[r] * weight[c]
pub fn rms_norm_forward(x: &Tensor, weight: &[f32], eps: f32, out: &mut Tensor, rms_inv: &mut [f32]) {
    let rows = x.rows;
    let cols = x.cols;
    for r in 0..rows {
        let xr = x.row(r);
        let mut ss = 0.0f32;
        for &v in xr {
            ss += v * v;
        }
        let inv = 1.0 / (ss / cols as f32 + eps).sqrt();
        rms_inv[r] = inv;
        let yr = out.row_mut(r);
        for c in 0..cols {
            yr[c] = xr[c] * inv * weight[c];
        }
    }
}

/// RMSNorm backward accumulating into dx and dweight.
pub fn rms_norm_backward(
    x: &Tensor,
    weight: &[f32],
    rms_inv: &[f32],
    dy: &Tensor,
    dx: &mut Tensor,
    dweight: &mut [f32],
) {
    let rows = x.rows;
    let cols = x.cols;
    let inv_cols = 1.0 / cols as f32;
    for r in 0..rows {
        let xr = x.row(r);
        let dyr = dy.row(r);
        let inv = rms_inv[r];
        let inv3 = inv * inv * inv;
        let mut dot = 0.0f32;
        for c in 0..cols {
            dot += dyr[c] * weight[c] * xr[c];
            dweight[c] += dyr[c] * xr[c] * inv;
        }
        let dxr = dx.row_mut(r);
        let coeff = dot * inv3 * inv_cols;
        for c in 0..cols {
            dxr[c] += dyr[c] * weight[c] * inv - xr[c] * coeff;
        }
    }
}

/// In-place softmax over a slice.
#[inline]
pub fn softmax_inplace(x: &mut [f32]) {
    let mut max_v = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Cross-entropy loss and gradient w.r.t. logits.
/// logits: (seq_len, vocab_size), targets: [seq_len]
/// Writes dlogits = (softmax(logits) - one_hot(targets)) / seq_len.
pub fn cross_entropy_loss_and_grad(
    logits: &Tensor,
    targets: &[usize],
    dlogits: &mut Tensor,
) -> f32 {
    let seq_len = logits.rows;
    debug_assert_eq!(targets.len(), seq_len);

    let inv_n = 1.0 / seq_len as f32;
    let mut total_loss = 0.0f32;
    for t in 0..seq_len {
        let src = logits.row(t);
        let dst = dlogits.row_mut(t);
        dst.copy_from_slice(src);
        softmax_inplace(dst);
        let tgt = targets[t];
        let p = dst[tgt].max(1e-12);
        total_loss -= p.ln();
        dst[tgt] -= 1.0;
        for v in dst.iter_mut() {
            *v *= inv_n;
        }
    }
    total_loss * inv_n
}

#[inline]
pub fn silu(x: f32) -> f32 {
    let sig = 1.0 / (1.0 + (-x).exp());
    x * sig
}

#[inline]
pub fn silu_grad(x: f32) -> f32 {
    let sig = 1.0 / (1.0 + (-x).exp());
    sig * (1.0 + x * (1.0 - sig))
}
