use std::ffi::c_int;

use crate::core::dtype::DType;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct BlockQ8KAct {
    pub qs: [i8; 256],
    pub bsums: [i16; 8],
    pub d: f32,
    pub _pad: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ8_0Act {
    pub qs: [i8; 32],
    pub d: f32,
    pub d_sum8: f32,
}

const _: () = {
    assert!(std::mem::size_of::<BlockQ8KAct>() == 288);
    assert!(std::mem::size_of::<BlockQ8_0Act>() == 40);
};

extern "C" {
    fn nx_init();
    fn nx_reload_config();
    fn nx_avx2_ok() -> c_int;
    fn nx_neon_ok() -> c_int;
    fn nx_has_quant_kernel(type_: c_int) -> c_int;
    fn nx_has_quant_multi_kernel(type_: c_int) -> c_int;
    fn nx_pairs_kernel_ok(type_: c_int) -> c_int;
    fn nx_has_q8_kernel(type_: c_int) -> c_int;

    fn nx_dot_f32(a: *const f32, b: *const f32, n: usize) -> f32;
    fn nx_dot_f16(src: *const u16, x: *const f32, n: usize) -> f32;
    fn nx_dot_f16_self(src: *const u16, n: usize) -> f32;
    fn nx_dot_bf16(src: *const u16, x: *const f32, n: usize) -> f32;
    fn nx_dot_f16_group(k: *const u16, q: *const f32, dim: usize, sc: *mut f32, g: c_int);
    fn nx_axpy_f16_group(v: *const u16, sc: *const f32, out: *mut f32, dim: usize, g: c_int);
    fn nx_dot_f32_group(k: *const f32, q: *const f32, dim: usize, sc: *mut f32, g: c_int);
    fn nx_axpy_f32_group(v: *const f32, sc: *const f32, out: *mut f32, dim: usize, g: c_int);
    fn nx_dot_i8_group(
        k: *const i8,
        k_scale: f32,
        q: *const f32,
        dim: usize,
        sc: *mut f32,
        g: c_int,
    );
    fn nx_axpy_i8_group(
        v: *const i8,
        v_scale: f32,
        sc: *const f32,
        out: *mut f32,
        dim: usize,
        g: c_int,
    );
    fn nx_axpy_f16_group_block(
        v_base: *const u16,
        v_stride: usize,
        scores: *const f32,
        score_stride: usize,
        n_keys: usize,
        out: *mut f32,
        dim: usize,
        g: c_int,
    );
    fn nx_axpy_i8_group_block(
        v_base: *const i8,
        v_stride: usize,
        v_scales: *const f32,
        v_scale_stride: usize,
        scores: *const f32,
        score_stride: usize,
        n_keys: usize,
        out: *mut f32,
        dim: usize,
        g: c_int,
    );
    fn nx_axpy_f32_group_block(
        v_base: *const f32,
        v_stride: usize,
        scores: *const f32,
        score_stride: usize,
        n_keys: usize,
        out: *mut f32,
        dim: usize,
        g: c_int,
    );
    fn nx_wht_f32(x: *mut f32, n: usize);
    fn nx_moe_combine4_f32(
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
    );
    fn nx_argmax_f32(x: *const f32, n: usize) -> usize;
    fn nx_axpy_f32(dst: *mut f32, src: *const f32, w: f32, n: usize);
    fn nx_axpy_f16(dst: *mut f32, src: *const u16, w: f32, n: usize);
    fn nx_vec_add(dst: *mut f32, src: *const f32, n: usize);
    fn nx_vec_scale(dst: *mut f32, scale: f32, n: usize);
    fn nx_rmsnorm_apply(out: *mut f32, x: *const f32, weight: *const f32, scale: f32, n: usize);
    fn nx_convert_f16(src: *const u16, dst: *mut f32, n: usize);
    fn nx_convert_bf16(src: *const u16, dst: *mut f32, n: usize);
    fn nx_convert_i8_scaled(src: *const i8, scale: f32, dst: *mut f32, n: usize);
    fn nx_f32_to_f16_bulk(src: *const f32, dst: *mut u16, n: usize);
    fn nx_quantize_i8(src: *const f32, dst: *mut i8, n: usize) -> f32;
    fn nx_quantize_i16(src: *const f32, dst: *mut i16, n: usize) -> f32;
    fn nx_softmax(x: *mut f32, n: usize);
    fn nx_softmax_ref(x: *mut f32, n: usize);
    fn nx_swiglu(gate: *mut f32, up: *const f32, n: usize);
    fn nx_swiglu_ref(gate: *mut f32, up: *const f32, n: usize);
    fn nx_silu(x: *mut f32, n: usize);
    fn nx_silu_ref(x: *mut f32, n: usize);
    fn nx_rope_apply(vec: *mut f32, head_dim: usize, cos_tab: *const f32, sin_tab: *const f32);
    fn nx_rope_apply_ref(
        vec: *mut f32,
        head_dim: usize,
        cos_tab: *const f32,
        sin_tab: *const f32,
    );
    fn nx_rope_inv_freq(inv_freq: *mut f32, head_dim: usize, theta: f32);
    fn nx_rope_precompute(cos_out: *mut f32, sin_out: *mut f32, head_dim: usize, position: usize, theta: f32);
    fn nx_rope_precompute_cached(
        cos_out: *mut f32,
        sin_out: *mut f32,
        inv_freq: *const f32,
        n: usize,
        position: usize,
    );
    fn nx_pack_pairs_i16(xq: *const i16, n_tokens: usize, cols: usize, xp: *mut i16);
    fn nx_prefetch(p: *const u8);

    fn nx_quant_row_dot(type_: c_int, src: *const u8, x: *const f32, n: usize) -> f32;
    fn nx_quant_row_dot_multi(
        type_: c_int,
        src: *const u8,
        x: *const f32,
        n_tokens: usize,
        cols: usize,
        y: *mut f32,
        y_stride: usize,
    );
    fn nx_quant_row_dot_multi_i16(
        type_: c_int,
        src: *const u8,
        xq: *const i16,
        sx: *const f32,
        n_tokens: usize,
        cols: usize,
        y: *mut f32,
        y_stride: usize,
        accumulate: bool,
    );
    fn nx_quant_rows_i16(
        type_: c_int,
        src: *const u8,
        xq: *const i16,
        scale: f32,
        n_rows: usize,
        cols: usize,
        y: *mut f32,
        accumulate: bool,
    );
    fn nx_quant_pairs_i16(
        type_: c_int,
        src: *const u8,
        xp: *const i16,
        pair_stride: usize,
        xq: *const i16,
        sx: *const f32,
        n_pairs: usize,
        cols: usize,
        y: *mut f32,
        y_stride: usize,
        accumulate: bool,
    );
    fn nx_quant_pairs_rows_i16(
        type_: c_int,
        src: *const u8,
        row_bytes: usize,
        xp: *const i16,
        pair_stride: usize,
        sx: *const f32,
        n_rows: usize,
        cols: usize,
        y: *mut f32,
        y_stride: usize,
        accumulate: bool,
    ) -> bool;
    fn nx_quantize_q8_k(src: *const f32, dst: *mut BlockQ8KAct, n: usize);
    fn nx_quantize_q8_0_padded(
        src: *const f32,
        native_n: usize,
        padded_n: usize,
        dst: *mut BlockQ8_0Act,
    );
    fn nx_quant_rows_q8(
        type_: c_int,
        src: *const u8,
        row_bytes: usize,
        xq: *const u8,
        n_rows: usize,
        cols: usize,
        y: *mut f32,
        bias: *const f32,
        accumulate: bool,
    );
    fn nx_quant_gemm_q8(
        type_: c_int,
        src: *const u8,
        row_bytes: usize,
        xq: *const u8,
        x_stride_bytes: usize,
        n_tokens: usize,
        n_rows: usize,
        cols: usize,
        y: *mut f32,
        y_stride: usize,
        bias: *const f32,
        accumulate: bool,
    );
}

#[inline]
fn ty(t: DType) -> c_int {
    t as c_int
}

pub fn init() {
    unsafe { nx_init() }
}

pub fn reload_config() {
    unsafe { nx_reload_config() }
}

#[inline]
pub fn avx2_ok() -> bool {
    unsafe { nx_avx2_ok() != 0 }
}

#[inline]
pub fn neon_ok() -> bool {
    unsafe { nx_neon_ok() != 0 }
}

#[inline]
pub fn fast_ok() -> bool {
    avx2_ok() || neon_ok()
}

#[inline]
pub unsafe fn prefetch(p: *const u8) {
    nx_prefetch(p)
}

#[inline]
pub unsafe fn dot_f32(a: *const f32, b: *const f32, n: usize) -> f32 {
    nx_dot_f32(a, b, n)
}

#[inline]
pub unsafe fn dot_f16(src: *const u16, x: *const f32, n: usize) -> f32 {
    nx_dot_f16(src, x, n)
}

#[inline]
pub unsafe fn dot_f16_self(src: *const u16, n: usize) -> f32 {
    nx_dot_f16_self(src, n)
}

#[inline]
pub unsafe fn dot_bf16(src: *const u16, x: *const f32, n: usize) -> f32 {
    nx_dot_bf16(src, x, n)
}

#[inline]
pub unsafe fn dot_f16_group<const G: usize>(
    k: *const u16,
    q: *const f32,
    dim: usize,
    sc: *mut f32,
) {
    nx_dot_f16_group(k, q, dim, sc, G as c_int)
}

#[inline]
pub unsafe fn axpy_f16_group<const G: usize>(
    v: *const u16,
    sc: *const f32,
    out: *mut f32,
    dim: usize,
) {
    nx_axpy_f16_group(v, sc, out, dim, G as c_int)
}

#[inline]
pub unsafe fn dot_f32_group_dyn(
    k: *const f32,
    q: *const f32,
    dim: usize,
    sc: *mut f32,
    g: usize,
) {
    nx_dot_f32_group(k, q, dim, sc, g as c_int)
}

#[inline]
pub unsafe fn axpy_f32_group_dyn(
    v: *const f32,
    sc: *const f32,
    out: *mut f32,
    dim: usize,
    g: usize,
) {
    nx_axpy_f32_group(v, sc, out, dim, g as c_int)
}

#[inline]
pub unsafe fn dot_f16_group_dyn(
    k: *const u16,
    q: *const f32,
    dim: usize,
    sc: *mut f32,
    g: usize,
) {
    nx_dot_f16_group(k, q, dim, sc, g as c_int)
}

#[inline]
pub unsafe fn dot_i8_group_dyn(
    k: *const i8,
    k_scale: f32,
    q: *const f32,
    dim: usize,
    sc: *mut f32,
    g: usize,
) {
    nx_dot_i8_group(k, k_scale, q, dim, sc, g as c_int)
}

#[inline]
pub unsafe fn axpy_i8_group_dyn(
    v: *const i8,
    v_scale: f32,
    sc: *const f32,
    out: *mut f32,
    dim: usize,
    g: usize,
) {
    nx_axpy_i8_group(v, v_scale, sc, out, dim, g as c_int)
}

#[inline]
pub unsafe fn axpy_f16_group_block(
    v_base: *const u16,
    v_stride: usize,
    scores: *const f32,
    score_stride: usize,
    n_keys: usize,
    out: *mut f32,
    dim: usize,
    g: usize,
) {
    nx_axpy_f16_group_block(
        v_base,
        v_stride,
        scores,
        score_stride,
        n_keys,
        out,
        dim,
        g as c_int,
    )
}

#[inline]
pub unsafe fn axpy_i8_group_block(
    v_base: *const i8,
    v_stride: usize,
    v_scales: *const f32,
    v_scale_stride: usize,
    scores: *const f32,
    score_stride: usize,
    n_keys: usize,
    out: *mut f32,
    dim: usize,
    g: usize,
) {
    nx_axpy_i8_group_block(
        v_base,
        v_stride,
        v_scales,
        v_scale_stride,
        scores,
        score_stride,
        n_keys,
        out,
        dim,
        g as c_int,
    )
}

#[inline]
pub unsafe fn axpy_f32_group_block(
    v_base: *const f32,
    v_stride: usize,
    scores: *const f32,
    score_stride: usize,
    n_keys: usize,
    out: *mut f32,
    dim: usize,
    g: usize,
) {
    nx_axpy_f32_group_block(
        v_base,
        v_stride,
        scores,
        score_stride,
        n_keys,
        out,
        dim,
        g as c_int,
    )
}

#[inline]
pub unsafe fn wht_f32(x: *mut f32, n: usize) {
    nx_wht_f32(x, n)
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
    nx_moe_combine4_f32(dst, s0, w0, s1, w1, s2, w2, s3, w3, n)
}

#[inline]
pub unsafe fn argmax_f32(x: *const f32, n: usize) -> usize {
    nx_argmax_f32(x, n)
}

#[inline]
pub unsafe fn axpy_f32(dst: *mut f32, src: *const f32, w: f32, n: usize) {
    nx_axpy_f32(dst, src, w, n)
}

#[inline]
pub unsafe fn axpy_f16(dst: *mut f32, src: *const u16, w: f32, n: usize) {
    nx_axpy_f16(dst, src, w, n)
}

#[inline]
pub unsafe fn vec_add(dst: *mut f32, src: *const f32, n: usize) {
    nx_vec_add(dst, src, n)
}

#[inline]
pub unsafe fn vec_scale(dst: *mut f32, scale: f32, n: usize) {
    nx_vec_scale(dst, scale, n)
}

#[inline]
pub unsafe fn rmsnorm_apply(
    out: *mut f32,
    x: *const f32,
    weight: *const f32,
    scale: f32,
    n: usize,
) {
    nx_rmsnorm_apply(out, x, weight, scale, n)
}

#[inline]
pub unsafe fn convert_f16(src: *const u16, tmp: *mut f32, n: usize) {
    nx_convert_f16(src, tmp, n)
}

#[inline]
pub unsafe fn convert_i8_scaled(src: *const u8, scale: f32, dst: *mut f32, n: usize) {
    nx_convert_i8_scaled(src as *const i8, scale, dst, n)
}

#[inline]
pub unsafe fn quantize_i8(src: *const f32, dst: *mut u8, n: usize) -> f32 {
    nx_quantize_i8(src, dst as *mut i8, n)
}

#[inline]
pub unsafe fn quantize_i16(src: *const f32, dst: *mut i16, n: usize) -> f32 {
    nx_quantize_i16(src, dst, n)
}

#[inline]
pub unsafe fn convert_bf16(src: *const u16, tmp: *mut f32, n: usize) {
    nx_convert_bf16(src, tmp, n)
}

#[inline]
pub unsafe fn softmax(x: *mut f32, n: usize) {
    nx_softmax(x, n)
}

#[inline]
pub unsafe fn softmax_wide(x: *mut f32, n: usize) {
    nx_softmax_ref(x, n)
}

#[inline]
pub unsafe fn swiglu(gate: *mut f32, up: *const f32, n: usize) {
    nx_swiglu(gate, up, n)
}

#[inline]
pub unsafe fn swiglu_wide(gate: *mut f32, up: *const f32, n: usize) {
    nx_swiglu_ref(gate, up, n)
}

#[inline]
pub unsafe fn silu(x: *mut f32, n: usize) {
    nx_silu(x, n)
}

#[inline]
pub unsafe fn silu_wide(x: *mut f32, n: usize) {
    nx_silu_ref(x, n)
}

#[inline]
pub unsafe fn rope_apply(vec: *mut f32, head_dim: usize, cos_tab: *const f32, sin_tab: *const f32) {
    nx_rope_apply(vec, head_dim, cos_tab, sin_tab)
}

#[inline]
pub unsafe fn rope_apply_wide(
    vec: *mut f32,
    head_dim: usize,
    cos_tab: *const f32,
    sin_tab: *const f32,
) {
    nx_rope_apply_ref(vec, head_dim, cos_tab, sin_tab)
}

#[inline]
pub unsafe fn rope_inv_freq(inv_freq: *mut f32, head_dim: usize, theta: f32) {
    nx_rope_inv_freq(inv_freq, head_dim, theta)
}

#[inline]
pub unsafe fn rope_precompute(
    cos_out: *mut f32,
    sin_out: *mut f32,
    head_dim: usize,
    position: usize,
    theta: f32,
) {
    nx_rope_precompute(cos_out, sin_out, head_dim, position, theta)
}

#[inline]
pub unsafe fn rope_precompute_cached(
    cos_out: *mut f32,
    sin_out: *mut f32,
    inv_freq: *const f32,
    n: usize,
    position: usize,
) {
    nx_rope_precompute_cached(cos_out, sin_out, inv_freq, n, position)
}

#[inline]
pub unsafe fn f32_to_f16_bulk(src: *const f32, dst: *mut u16, n: usize) {
    nx_f32_to_f16_bulk(src, dst, n)
}

#[inline]
pub unsafe fn pack_pairs_i16(xq: *const i16, n_tokens: usize, cols: usize, xp: *mut i16) {
    nx_pack_pairs_i16(xq, n_tokens, cols, xp)
}

#[inline]
pub fn has_quant_kernel(t: DType) -> bool {
    unsafe { nx_has_quant_kernel(ty(t)) != 0 }
}

#[inline]
pub unsafe fn quant_row_dot(t: DType, src: *const u8, x: *const f32, n: usize) -> f32 {
    nx_quant_row_dot(ty(t), src, x, n)
}

#[inline]
pub fn has_quant_multi_kernel(t: DType) -> bool {
    unsafe { nx_has_quant_multi_kernel(ty(t)) != 0 }
}

#[inline]
pub unsafe fn quant_row_dot_multi(
    t: DType,
    src: *const u8,
    x: *const f32,
    n_tokens: usize,
    cols: usize,
    y: *mut f32,
    y_stride: usize,
) {
    nx_quant_row_dot_multi(ty(t), src, x, n_tokens, cols, y, y_stride)
}

#[inline]
pub unsafe fn quant_row_dot_multi_i16(
    t: DType,
    src: *const u8,
    xq: *const i16,
    sx: *const f32,
    n_tokens: usize,
    cols: usize,
    y: *mut f32,
    y_stride: usize,
    accumulate: bool,
) {
    nx_quant_row_dot_multi_i16(ty(t), src, xq, sx, n_tokens, cols, y, y_stride, accumulate)
}

#[inline]
pub unsafe fn quant_rows_i16(
    t: DType,
    src: *const u8,
    xq: *const i16,
    scale: f32,
    n_rows: usize,
    cols: usize,
    y: *mut f32,
    accumulate: bool,
) {
    nx_quant_rows_i16(ty(t), src, xq, scale, n_rows, cols, y, accumulate)
}

#[inline]
pub fn pairs_kernel_ok(t: DType) -> bool {
    unsafe { nx_pairs_kernel_ok(ty(t)) != 0 }
}

#[inline]
pub unsafe fn quant_pairs_i16(
    t: DType,
    src: *const u8,
    xp: *const i16,
    pair_stride: usize,
    xq: *const i16,
    sx: *const f32,
    n_pairs: usize,
    cols: usize,
    y: *mut f32,
    y_stride: usize,
    accumulate: bool,
) {
    nx_quant_pairs_i16(
        ty(t),
        src,
        xp,
        pair_stride,
        xq,
        sx,
        n_pairs,
        cols,
        y,
        y_stride,
        accumulate,
    )
}

#[inline]
pub unsafe fn quant_pairs_rows_i16(
    t: DType,
    src: *const u8,
    row_bytes: usize,
    xp: *const i16,
    pair_stride: usize,
    sx: *const f32,
    n_rows: usize,
    cols: usize,
    y: *mut f32,
    y_stride: usize,
    accumulate: bool,
) -> bool {
    nx_quant_pairs_rows_i16(
        ty(t),
        src,
        row_bytes,
        xp,
        pair_stride,
        sx,
        n_rows,
        cols,
        y,
        y_stride,
        accumulate,
    )
}

#[inline]
pub fn has_q8_kernel(t: DType) -> bool {
    unsafe { nx_has_q8_kernel(ty(t)) != 0 }
}

#[inline]
pub unsafe fn quantize_q8_k(src: *const f32, dst: *mut BlockQ8KAct, n: usize) {
    nx_quantize_q8_k(src, dst, n)
}

#[inline]
pub unsafe fn quantize_q8_0_padded(
    src: *const f32,
    native_n: usize,
    padded_n: usize,
    dst: *mut BlockQ8_0Act,
) {
    nx_quantize_q8_0_padded(src, native_n, padded_n, dst)
}

#[inline]
pub unsafe fn quant_rows_q8(
    t: DType,
    src: *const u8,
    row_bytes: usize,
    xq: *const u8,
    n_rows: usize,
    cols: usize,
    y: *mut f32,
    bias: *const f32,
    accumulate: bool,
) {
    nx_quant_rows_q8(
        ty(t),
        src,
        row_bytes,
        xq,
        n_rows,
        cols,
        y,
        bias,
        accumulate,
    )
}

#[inline]
pub unsafe fn quant_gemm_q8(
    t: DType,
    src: *const u8,
    row_bytes: usize,
    xq: *const u8,
    x_stride_bytes: usize,
    n_tokens: usize,
    n_rows: usize,
    cols: usize,
    y: *mut f32,
    y_stride: usize,
    bias: *const f32,
    accumulate: bool,
) {
    nx_quant_gemm_q8(
        ty(t),
        src,
        row_bytes,
        xq,
        x_stride_bytes,
        n_tokens,
        n_rows,
        cols,
        y,
        y_stride,
        bias,
        accumulate,
    )
}

#[allow(dead_code)]
pub const NX_CORE: &str = "nx_core";
