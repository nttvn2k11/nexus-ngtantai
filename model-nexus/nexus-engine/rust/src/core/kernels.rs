use crate::core::simd;

#[inline]
pub unsafe fn dot_f32(a: *const f32, b: *const f32, n: usize) -> f32 {
    simd::dot_f32(a, b, n)
}

#[inline]
pub unsafe fn dot_f16(src: *const u16, x: *const f32, n: usize) -> f32 {
    simd::dot_f16(src, x, n)
}

#[inline]
pub unsafe fn dot_f16_self(src: *const u16, n: usize) -> f32 {
    simd::dot_f16_self(src, n)
}

#[inline]
pub unsafe fn dot_bf16(src: *const u16, x: *const f32, n: usize) -> f32 {
    simd::dot_bf16(src, x, n)
}

#[inline]
pub unsafe fn axpy_f32(dst: *mut f32, src: *const f32, w: f32, n: usize) {
    simd::axpy_f32(dst, src, w, n);
}

#[inline]
pub unsafe fn axpy_f16(dst: *mut f32, src: *const u16, w: f32, n: usize) {
    simd::axpy_f16(dst, src, w, n);
}

#[inline]
pub unsafe fn vec_add(dst: *mut f32, src: *const f32, n: usize) {
    simd::vec_add(dst, src, n);
}

#[inline]
pub unsafe fn vec_scale(dst: *mut f32, scale: f32, n: usize) {
    simd::vec_scale(dst, scale, n);
}

#[inline]
pub unsafe fn rmsnorm_apply(
    out: *mut f32,
    x: *const f32,
    weight: *const f32,
    scale: f32,
    n: usize,
) {
    simd::rmsnorm_apply(out, x, weight, scale, n);
}

#[inline]
pub unsafe fn swiglu(gate: *mut f32, up: *const f32, n: usize) {
    simd::swiglu(gate, up, n);
}

#[inline]
pub unsafe fn silu(x: *mut f32, n: usize) {
    simd::silu(x, n);
}

#[inline]
pub unsafe fn softmax(x: *mut f32, n: usize) {
    simd::softmax(x, n);
}

#[inline]
pub unsafe fn rope_apply(vec: *mut f32, head_dim: usize, cos_tab: *const f32, sin_tab: *const f32) {
    simd::rope_apply(vec, head_dim, cos_tab, sin_tab);
}

#[inline]
pub unsafe fn f32_to_f16_bulk(src: *const f32, dst: *mut u16, n: usize) {
    simd::f32_to_f16_bulk(src, dst, n);
}

#[inline]
pub unsafe fn convert_f16(src: *const u16, tmp: *mut f32, n: usize) {
    simd::convert_f16(src, tmp, n);
}

#[inline]
pub unsafe fn convert_bf16(src: *const u16, tmp: *mut f32, n: usize) {
    simd::convert_bf16(src, tmp, n);
}

#[inline]
pub unsafe fn convert_i8_scaled(src: *const u8, scale: f32, dst: *mut f32, n: usize) {
    simd::convert_i8_scaled(src, scale, dst, n);
}

#[inline]
pub unsafe fn quantize_i8(src: *const f32, dst: *mut u8, n: usize) -> f32 {
    simd::quantize_i8(src, dst, n)
}

#[inline]
pub unsafe fn quantize_i16(src: *const f32, dst: *mut i16, n: usize) -> f32 {
    simd::quantize_i16(src, dst, n)
}
pub unsafe fn pack_pairs_i16(xq: *const i16, n_tokens: usize, cols: usize, xp: *mut i16) {
    simd::pack_pairs_i16(xq, n_tokens, cols, xp);
}

#[inline]
pub unsafe fn wht_f32(x: *mut f32, n: usize) {
    simd::wht_f32(x, n);
}

#[inline]
pub unsafe fn moe_combine4_f32(
    dst: *mut f32,
    s0: *const f32,
    w0: f32,
    s1: *const f32,
    w1: f32,
    s2: *const f32,
    w2: f32,
    s3: *const f32,
    w3: f32,
    n: usize,
) {
    simd::moe_combine4_f32(dst, s0, w0, s1, w1, s2, w2, s3, w3, n);
}

#[inline]
pub unsafe fn argmax_f32(x: *const f32, n: usize) -> usize {
    simd::argmax_f32(x, n)
}
