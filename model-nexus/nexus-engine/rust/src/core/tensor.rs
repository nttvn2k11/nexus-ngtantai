use crate::core::dtype::DType;
use crate::error::NX_MAX_DIMS;

#[derive(Clone, Copy)]
pub struct Tensor {
    pub name: Option<&'static str>,
    pub type_: DType,
    pub ndims: u32,
    pub dims: [u64; NX_MAX_DIMS],
    pub data: *const u8,
    pub n_elements: u64,
}

impl Tensor {
    pub fn empty() -> Tensor {
        Tensor {
            name: None,
            type_: DType::F32,
            ndims: 0,
            dims: [0; NX_MAX_DIMS],
            data: std::ptr::null(),
            n_elements: 0,
        }
    }
}

unsafe impl Send for Tensor {}
unsafe impl Sync for Tensor {}

#[inline]
pub fn tensor_row_size(t: &Tensor) -> usize {
    let cols = t.dims[0] as usize;
    let block = t.type_.type_block();
    let bsize = t.type_.type_size();
    if block <= 0 {
        return 0;
    }
    (cols / block as usize) * bsize
}

#[inline]
pub fn tensor_numel(t: &Tensor) -> u64 {
    let mut n: u64 = 1;
    for i in 0..t.ndims as usize {
        n *= t.dims[i];
    }
    n
}
