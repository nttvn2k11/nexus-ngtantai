use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{Device, Module, Tensor};

use crate::core::dtype::DType;
use crate::core::ops::MatmulJob;
use crate::core::tensor::{tensor_row_size, Tensor as NxTensor};

pub fn is_enabled() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        std::env::var("NEXUS_CANDLE")
            .map(|v| !v.is_empty() && v != "0")
            .unwrap_or(false)
    })
}

fn ggml_dtype(t: DType) -> Option<GgmlDType> {
    Some(match t {
        DType::F32 => GgmlDType::F32,
        DType::F16 => GgmlDType::F16,
        DType::BF16 => GgmlDType::BF16,
        DType::Q4_0 => GgmlDType::Q4_0,
        DType::Q4_1 => GgmlDType::Q4_1,
        DType::Q5_0 => GgmlDType::Q5_0,
        DType::Q5_1 => GgmlDType::Q5_1,
        DType::Q8_0 => GgmlDType::Q8_0,
        DType::Q8_1 => GgmlDType::Q8_1,
        DType::Q2K => GgmlDType::Q2K,
        DType::Q3K => GgmlDType::Q3K,
        DType::Q4K => GgmlDType::Q4K,
        DType::Q5K => GgmlDType::Q5K,
        DType::Q6K => GgmlDType::Q6K,
        DType::Q8K => GgmlDType::Q8K,
        _ => return None,
    })
}

type WeightKey = (usize, usize, usize, u32);

pub struct Candle {
    device: Device,
    cache: HashMap<WeightKey, Arc<QMatMul>>,
}

impl Candle {
    pub fn new() -> candle_core::Result<Self> {
        Ok(Self {
            device: Device::Cpu,
            cache: HashMap::new(),
        })
    }

    fn supports(w: &NxTensor) -> bool {
        let gd = match ggml_dtype(w.type_) {
            Some(d) => d,
            None => return false,
        };
        let cols = w.dims[0] as usize;
        let block = gd.block_size();
        block > 0 && cols % block == 0 && cols > 0 && w.dims[1] > 0
    }

    fn qmatmul(&mut self, w: &NxTensor) -> candle_core::Result<Arc<QMatMul>> {
        let cols = w.dims[0] as usize;
        let rows = w.dims[1] as usize;
        let key: WeightKey = (w.data as usize, cols, rows, w.type_ as u32);
        if let Some(m) = self.cache.get(&key) {
            return Ok(m.clone());
        }
        let gd = ggml_dtype(w.type_)
            .ok_or_else(|| candle_core::Error::Msg("unsupported dtype for candle".into()))?;
        let nbytes = rows * tensor_row_size(w);
        let data: &[u8] = unsafe { std::slice::from_raw_parts(w.data, nbytes) };
        let storage = QStorage::from_data(Cow::Borrowed(data), &self.device, gd)?;
        let qtensor = QTensor::new(storage, (rows, cols))?;
        let mm = QMatMul::from_qtensor(qtensor)?;
        let arc = Arc::new(mm);
        self.cache.insert(key, arc.clone());
        Ok(arc)
    }

    pub unsafe fn matmul(
        &mut self,
        w: &NxTensor,
        x: *const f32,
        bias: *const f32,
        n_tokens: usize,
        y: *mut f32,
        accum: bool,
    ) -> bool {
        if n_tokens == 0 || !Self::supports(w) {
            return false;
        }
        let cols = w.dims[0] as usize;
        let rows = w.dims[1] as usize;
        let mm = match self.qmatmul(w) {
            Ok(m) => m,
            Err(_) => return false,
        };
        let xs = std::slice::from_raw_parts(x, n_tokens * cols);
        let input = match Tensor::from_slice(xs, (n_tokens, cols), &self.device) {
            Ok(t) => t,
            Err(_) => return false,
        };
        let out = match mm.forward(&input) {
            Ok(t) => t,
            Err(_) => return false,
        };
        let v: Vec<f32> = match out.flatten_all().and_then(|t| t.to_vec1::<f32>()) {
            Ok(v) => v,
            Err(_) => return false,
        };
        let has_bias = !bias.is_null();
        if accum {
            for t in 0..n_tokens {
                let yrow = y.add(t * rows);
                for r in 0..rows {
                    let b = if has_bias { *bias.add(r) } else { 0.0 };
                    *yrow.add(r) += v[t * rows + r] + b;
                }
            }
        } else {
            for t in 0..n_tokens {
                let yrow = y.add(t * rows);
                for r in 0..rows {
                    let b = if has_bias { *bias.add(r) } else { 0.0 };
                    *yrow.add(r) = v[t * rows + r] + b;
                }
            }
        }
        true
    }

    pub unsafe fn matmul_batch(&mut self, jobs: &[MatmulJob]) -> bool {
        if jobs.is_empty() {
            return true;
        }
        for j in jobs {
            if j.n_tokens == 0 || !Self::supports(&j.w) {
                return false;
            }
        }
        for j in jobs {
            if !self.matmul(&j.w, j.x, j.bias, j.n_tokens, j.y, false) {
                return false;
            }
        }
        true
    }
}