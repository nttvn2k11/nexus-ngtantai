use std::ffi::c_int;

use crate::core::dtype::DType;
use crate::core::tensor::{tensor_row_size, Tensor};

thread_local! {
    static DOT_TMP: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn dot_tmp() -> &'static mut [f32] {
    DOT_TMP.with(|c| {
        let mut b = c.borrow_mut();
        if b.len() < 256 {
            b.resize(256, 0.0);
        }
        unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr(), 256) }
    })
}

extern "C" {
    fn nx_fp16_to_fp32(h: u16) -> f32;
    fn nx_fp32_to_fp16(f: f32) -> u16;
    fn nx_bf16_to_fp32(h: u16) -> f32;
    fn nx_fp32_to_bf16(f: f32) -> u16;
    fn nx_dequantize_row(type_: c_int, src: *const u8, dst: *mut f32, n: usize);
    fn nx_dequantize_tensor(type_: c_int, src: *const u8, cols: usize, rows: usize, dst: *mut f32);
    fn nx_row_dot(type_: c_int, src: *const u8, x: *const f32, n: usize, tmp: *mut f32) -> f32;
    fn nx_row_dot_multi(
        type_: c_int,
        src: *const u8,
        x: *const f32,
        n_tokens: usize,
        cols: usize,
        y: *mut f32,
        y_stride: usize,
        tmp: *mut f32,
    );
}

#[inline]
fn ty(t: DType) -> c_int {
    t as c_int
}

#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    unsafe { nx_fp16_to_fp32(h) }
}

#[inline(always)]
pub fn f32_to_f16(f: f32) -> u16 {
    unsafe { nx_fp32_to_fp16(f) }
}

#[inline(always)]
pub fn bf16_to_f32(h: u16) -> f32 {
    unsafe { nx_bf16_to_fp32(h) }
}

#[inline(always)]
pub fn f32_to_bf16(f: f32) -> u16 {
    unsafe { nx_fp32_to_bf16(f) }
}

pub unsafe fn dequantize_row(type_: DType, src: *const u8, dst: *mut f32, n: usize) {
    nx_dequantize_row(ty(type_), src, dst, n)
}

pub unsafe fn dequantize_tensor(t: &Tensor, dst: *mut f32) {
    let cols = t.dims[0] as usize;
    if cols == 0 {
        return;
    }
    let rows = (t.n_elements as usize) / cols;
    nx_dequantize_tensor(ty(t.type_), t.data, cols, rows, dst)
}

pub unsafe fn row_dot(type_: DType, src: *const u8, x: *const f32, n: usize) -> f32 {
    nx_row_dot(ty(type_), src, x, n, dot_tmp().as_mut_ptr())
}

pub unsafe fn row_dot_multi(
    type_: DType,
    src: *const u8,
    x: *const f32,
    n_tokens: usize,
    cols: usize,
    y: *mut f32,
    y_stride: usize,
) {
    nx_row_dot_multi(
        ty(type_),
        src,
        x,
        n_tokens,
        cols,
        y,
        y_stride,
        dot_tmp().as_mut_ptr(),
    )
}

pub fn row_size(t: &Tensor) -> usize {
    tensor_row_size(t)
}
