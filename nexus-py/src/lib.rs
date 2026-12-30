//! PyO3 bindings exposing `nexus-rust-trainer` to Python.
//!
//! Python handles the UI / CLI / API layer, while heavy compute (model init,
//! forward/backward passes, AdamW optimizer steps, and tensor kernels) runs in Rust.

use nexus_rust_trainer::attention_lens::AttentionLens;
use nexus_rust_trainer::checkpoint::{load_checkpoint, save_checkpoint};
use nexus_rust_trainer::config::{ModelConfig, TrainConfig};
use nexus_rust_trainer::dataset::ByteDataset;
use nexus_rust_trainer::nextgen::NextGenConfig;
use nexus_rust_trainer::optimizer::cosine_lr;
use nexus_rust_trainer::tensor::{
    cross_entropy_loss_and_grad, matmul_ab_t, rms_norm_forward, Tensor,
};
use nexus_rust_trainer::trainer::Trainer;
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;

#[pyclass(name = "ModelConfig", module = "nexus_rs")]
#[derive(Clone, Debug)]
pub struct PyModelConfig {
    inner: ModelConfig,
}

#[pymethods]
impl PyModelConfig {
    #[new]
    #[pyo3(signature = (
        vocab_size=256,
        hidden_size=64,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
        max_seq_len=128,
        rms_norm_eps=1e-5
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        vocab_size: usize,
        hidden_size: usize,
        num_layers: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        intermediate_size: usize,
        max_seq_len: usize,
        rms_norm_eps: f32,
    ) -> Self {
        Self {
            inner: ModelConfig {
                vocab_size,
                hidden_size,
                num_layers,
                num_heads,
                num_kv_heads,
                head_dim,
                intermediate_size,
                max_seq_len,
                rms_norm_eps,
            },
        }
    }

    #[staticmethod]
    fn tiny() -> Self {
        Self {
            inner: ModelConfig::tiny(),
        }
    }

    #[staticmethod]
    fn small() -> Self {
        Self {
            inner: ModelConfig::small(),
        }
    }

    fn num_parameters(&self) -> usize {
        self.inner.num_parameters()
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size
    }

    #[getter]
    fn hidden_size(&self) -> usize {
        self.inner.hidden_size
    }

    #[getter]
    fn num_layers(&self) -> usize {
        self.inner.num_layers
    }

    #[getter]
    fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

#[pyclass(name = "TrainConfig", module = "nexus_rs")]
#[derive(Clone, Debug)]
pub struct PyTrainConfig {
    inner: TrainConfig,
}

#[pymethods]
impl PyTrainConfig {
    #[new]
    #[pyo3(signature = (
        learning_rate=3e-3,
        min_lr=3e-4,
        weight_decay=0.01,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        grad_clip=1.0,
        warmup_steps=10,
        total_steps=100,
        seq_len=32,
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        learning_rate: f32,
        min_lr: f32,
        weight_decay: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        grad_clip: f32,
        warmup_steps: usize,
        total_steps: usize,
        seq_len: usize,
        seed: u64,
    ) -> Self {
        Self {
            inner: TrainConfig {
                learning_rate,
                min_lr,
                weight_decay,
                beta1,
                beta2,
                eps,
                grad_clip,
                warmup_steps,
                total_steps,
                seq_len,
                seed,
            },
        }
    }

    #[getter]
    fn seq_len(&self) -> usize {
        self.inner.seq_len
    }

    #[getter]
    fn total_steps(&self) -> usize {
        self.inner.total_steps
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

#[pyclass(name = "StepMetrics", module = "nexus_rs")]
#[derive(Clone, Debug)]
pub struct PyStepMetrics {
    #[pyo3(get)]
    pub step: usize,
    #[pyo3(get)]
    pub loss: f32,
    #[pyo3(get)]
    pub lr: f32,
    #[pyo3(get)]
    pub grad_norm: f32,
    #[pyo3(get)]
    pub tokens_per_sec: f64,
}

#[pymethods]
impl PyStepMetrics {
    fn __repr__(&self) -> String {
        format!(
            "StepMetrics(step={}, loss={:.4}, lr={:.6}, grad_norm={:.4}, tokens_per_sec={:.1})",
            self.step, self.loss, self.lr, self.grad_norm, self.tokens_per_sec
        )
    }
}

#[pyclass(name = "Trainer", module = "nexus_rs")]
pub struct PyTrainer {
    inner: Trainer,
}

#[pymethods]
impl PyTrainer {
    #[new]
    fn new(model_cfg: &PyModelConfig, train_cfg: &PyTrainConfig) -> Self {
        Self {
            inner: Trainer::new(model_cfg.inner.clone(), train_cfg.inner.clone()),
        }
    }

    fn train_step(
        &mut self,
        step: usize,
        tokens: Vec<usize>,
        targets: Vec<usize>,
    ) -> PyResult<PyStepMetrics> {
        if tokens.len() != targets.len() {
            return Err(PyValueError::new_err(format!(
                "tokens length ({}) must equal targets length ({})",
                tokens.len(),
                targets.len()
            )));
        }
        let m = self.inner.train_step(step, &tokens, &targets);
        Ok(PyStepMetrics {
            step: m.step,
            loss: m.loss,
            lr: m.lr,
            grad_norm: m.grad_norm,
            tokens_per_sec: m.tokens_per_sec,
        })
    }

    fn num_parameters(&self) -> usize {
        self.inner.model.cfg.num_parameters()
    }

    fn save_checkpoint(&self, path: &str) -> PyResult<()> {
        save_checkpoint(&self.inner.model, path)
            .map_err(|e| PyIOError::new_err(format!("failed to save checkpoint: {e}")))
    }

    fn load_checkpoint(&mut self, path: &str) -> PyResult<()> {
        let model = load_checkpoint(path)
            .map_err(|e| PyIOError::new_err(format!("failed to load checkpoint: {e}")))?;
        self.inner.model = model;
        Ok(())
    }

    fn get_lr(&self, step: usize) -> f32 {
        cosine_lr(step, &self.inner.train_cfg)
    }
}

#[pyclass(name = "AttentionLens", module = "nexus_rs")]
#[derive(Clone, Debug)]
pub struct PyAttentionLens {
    inner: AttentionLens,
}

#[pymethods]
impl PyAttentionLens {
    #[new]
    fn new(num_heads: usize) -> Self {
        Self {
            inner: AttentionLens::new(num_heads),
        }
    }

    fn effective_scale(&self, head: usize, head_dim: usize) -> PyResult<f32> {
        if head >= self.inner.raw_temp.len() {
            return Err(PyValueError::new_err(format!(
                "head index {head} out of range (num_heads={})",
                self.inner.raw_temp.len()
            )));
        }
        Ok(self.inner.effective_scale(head, head_dim))
    }

    #[getter]
    fn raw_temp(&self) -> Vec<f32> {
        self.inner.raw_temp.clone()
    }
}

/// Computes `C = A @ B^T` in Rust where `A` is `(m, k)` and `B` is `(n, k)`.
#[pyfunction]
fn py_matmul_ab_t(a: Vec<f32>, b: Vec<f32>, m: usize, k: usize, n: usize) -> PyResult<Vec<f32>> {
    if a.len() != m * k {
        return Err(PyValueError::new_err(format!(
            "expected a.len() == {} ({}x{}), got {}",
            m * k,
            m,
            k,
            a.len()
        )));
    }
    if b.len() != n * k {
        return Err(PyValueError::new_err(format!(
            "expected b.len() == {} ({}x{}), got {}",
            n * k,
            n,
            k,
            b.len()
        )));
    }
    let ta = Tensor::from_vec(a, m, k);
    let tb = Tensor::from_vec(b, n, k);
    let mut tc = Tensor::zeros(m, n);
    matmul_ab_t(&ta, &tb, &mut tc);
    Ok(tc.data)
}

/// Computes RMSNorm forward pass in Rust.
#[pyfunction]
fn rms_norm(x: Vec<f32>, weight: Vec<f32>, rows: usize, cols: usize, eps: f32) -> PyResult<Vec<f32>> {
    if x.len() != rows * cols {
        return Err(PyValueError::new_err(format!(
            "expected x.len() == {} ({}x{}), got {}",
            rows * cols,
            rows,
            cols,
            x.len()
        )));
    }
    if weight.len() != cols {
        return Err(PyValueError::new_err(format!(
            "expected weight.len() == {cols}, got {}",
            weight.len()
        )));
    }
    let tx = Tensor::from_vec(x, rows, cols);
    let mut out = Tensor::zeros(rows, cols);
    let mut inv = vec![0.0f32; rows];
    rms_norm_forward(&tx, &weight, eps, &mut out, &mut inv);
    Ok(out.data)
}

/// Computes cross-entropy loss and gradient in Rust; returns `(loss, dlogits)`.
#[pyfunction]
fn cross_entropy_loss(
    logits: Vec<f32>,
    targets: Vec<usize>,
    rows: usize,
    cols: usize,
) -> PyResult<(f32, Vec<f32>)> {
    if logits.len() != rows * cols {
        return Err(PyValueError::new_err(format!(
            "expected logits.len() == {} ({}x{}), got {}",
            rows * cols,
            rows,
            cols,
            logits.len()
        )));
    }
    if targets.len() != rows {
        return Err(PyValueError::new_err(format!(
            "expected targets.len() == {rows}, got {}",
            targets.len()
        )));
    }
    let tlogits = Tensor::from_vec(logits, rows, cols);
    let mut dlogits = Tensor::zeros(rows, cols);
    let loss = cross_entropy_loss_and_grad(&tlogits, &targets, &mut dlogits);
    Ok((loss, dlogits.data))
}

/// Computes cosine learning-rate schedule value in Rust.
#[pyfunction]
fn py_cosine_lr(step: usize, train_cfg: &PyTrainConfig) -> f32 {
    cosine_lr(step, &train_cfg.inner)
}

#[pyclass(name = "ByteDataset", module = "nexus_rs")]
pub struct PyByteDataset {
    inner: ByteDataset,
}

#[pymethods]
impl PyByteDataset {
    #[staticmethod]
    fn from_file(path: &str, vocab_size: usize) -> PyResult<Self> {
        let inner = ByteDataset::from_file(path, vocab_size)
            .map_err(|e| PyIOError::new_err(format!("failed to load dataset: {e}")))?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_synthetic(length: usize, vocab_size: usize) -> Self {
        Self {
            inner: ByteDataset::from_synthetic(length, vocab_size),
        }
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    fn next_batch(&mut self, seq_len: usize) -> PyResult<(Vec<usize>, Vec<usize>)> {
        if self.inner.len() < 2 {
            return Err(PyValueError::new_err("dataset must have at least 2 tokens"));
        }
        let mut inputs = Vec::with_capacity(seq_len);
        let mut targets = Vec::with_capacity(seq_len);
        self.inner.next_batch(seq_len, &mut inputs, &mut targets);
        Ok((inputs, targets))
    }
}

#[pyclass(name = "NextGenConfig", module = "nexus_rs")]
#[derive(Clone, Debug)]
pub struct PyNextGenConfig {
    inner: NextGenConfig,
}

#[pymethods]
impl PyNextGenConfig {
    #[new]
    #[pyo3(signature = (
        vocab_size=256,
        d_model=64,
        n_layers=12,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=128,
        max_ctx=256,
        attn_every=3,
        use_qk_norm=true,
        use_mtp_head=true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        vocab_size: usize,
        d_model: usize,
        n_layers: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        d_ff: usize,
        max_ctx: usize,
        attn_every: usize,
        use_qk_norm: bool,
        use_mtp_head: bool,
    ) -> Self {
        Self {
            inner: NextGenConfig {
                vocab_size,
                d_model,
                n_layers,
                n_heads,
                n_kv_heads,
                head_dim,
                d_ff,
                max_ctx,
                attn_every,
                use_qk_norm,
                use_mtp_head,
            },
        }
    }

    fn is_attention_layer(&self, layer_idx: usize) -> bool {
        self.inner.is_attention_layer(layer_idx)
    }

    fn attention_layer_count(&self) -> usize {
        self.inner.attention_layer_count()
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pyfunction]
fn has_engine_feature() -> bool {
    cfg!(feature = "engine")
}

#[pymodule]
fn nexus_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyModelConfig>()?;
    m.add_class::<PyTrainConfig>()?;
    m.add_class::<PyStepMetrics>()?;
    m.add_class::<PyTrainer>()?;
    m.add_class::<PyAttentionLens>()?;
    m.add_class::<PyByteDataset>()?;
    m.add_class::<PyNextGenConfig>()?;
    m.add_function(wrap_pyfunction!(py_matmul_ab_t, m)?)?;
    m.add_function(wrap_pyfunction!(rms_norm, m)?)?;
    m.add_function(wrap_pyfunction!(cross_entropy_loss, m)?)?;
    m.add_function(wrap_pyfunction!(py_cosine_lr, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(has_engine_feature, m)?)?;
    Ok(())
}
