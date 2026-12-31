#![allow(unexpected_cfgs)]
//! Optional backend adapters for `burn` and `candle-core`.
//!
//! Enable via Cargo features:
//! - `--features burn-backend` (Burn 0.16.1 with `NdArray` + `Autodiff`)
//! - `--features candle-backend` (Candle-Core 0.8.4)
//!
//! Note: `dfdx` is not present in the local Cargo cache.

/// Returns the list of compiled-in ML framework backends.
pub fn available_backends() -> Vec<&'static str> {
    #[allow(unused_mut)]
    let mut out = vec!["nexus-native (matrixmultiply + rayon)"];
    #[cfg(feature = "burn-backend")]
    out.push("burn (0.16.1, ndarray + autodiff)");
    #[cfg(feature = "candle-backend")]
    out.push("candle-core (0.8.4)");
    out
}

#[cfg(feature = "burn-backend")]
pub mod burn_backend {
    use burn::backend::{Autodiff, NdArray};
    use burn::tensor::{Tensor as BurnTensor, TensorData};

    pub type TrainBackend = Autodiff<NdArray<f32>>;

    /// Quick smoke helper showing Burn autodiff matmul + backward.
    pub fn matmul_sum_grad(m: usize, k: usize, n: usize) -> f32 {
        let device = Default::default();
        let a = BurnTensor::<TrainBackend, 2>::from_data(
            TensorData::new(vec![0.01f32; m * k], [m, k]),
            &device,
        )
        .require_grad();
        let b = BurnTensor::<TrainBackend, 2>::from_data(
            TensorData::new(vec![0.02f32; k * n], [k, n]),
            &device,
        )
        .require_grad();
        let loss = a.clone().matmul(b).sum();
        let _grads = loss.backward();
        loss.into_scalar()
    }
}

#[cfg(feature = "candle-backend")]
pub mod candle_backend {
    use candle_core::{Device, Result, Tensor as CandleTensor};

    /// Quick smoke helper showing Candle tensor matmul on CPU.
    pub fn matmul_sum(m: usize, k: usize, n: usize) -> Result<f32> {
        let device = Device::Cpu;
        let a = CandleTensor::full(0.01f32, (m, k), &device)?;
        let b = CandleTensor::full(0.02f32, (k, n), &device)?;
        let loss = a.matmul(&b)?.sum_all()?;
        loss.to_scalar::<f32>()
    }
}
