#include "nx_internal.h"

#include <string.h>

static inline int nx_fast_ok(void) {
    return nx_avx2_ok() || nx_neon_ok();
}

#if defined(__x86_64__) || defined(__i386__)
#define NX_HAVE_AVX2_TUS 1
#else
#define NX_HAVE_AVX2_TUS 0
#endif

#if defined(__aarch64__)
#define nx_avx2_dot_f32 nx_neon_dot_f32
#define nx_avx2_dot_f16 nx_neon_dot_f16
#define nx_avx2_dot_f16_self nx_neon_dot_f16_self
#define nx_avx2_dot_bf16 nx_neon_dot_bf16
#define nx_avx2_dot_f16_group nx_neon_dot_f16_group
#define nx_avx2_axpy_f16_group nx_neon_axpy_f16_group
#define nx_avx2_dot_f32_group nx_neon_dot_f32_group
#define nx_avx2_axpy_f32_group nx_neon_axpy_f32_group
#define nx_avx2_dot_i8_group nx_neon_dot_i8_group
#define nx_avx2_axpy_i8_group nx_neon_axpy_i8_group
#define nx_avx2_axpy_f16_group_block nx_neon_axpy_f16_group_block
#define nx_avx2_axpy_i8_group_block nx_neon_axpy_i8_group_block
#define nx_avx2_axpy_f32_group_block nx_neon_axpy_f32_group_block
#define nx_avx2_wht_f32 nx_neon_wht_f32
#define nx_avx2_moe_combine4_f32 nx_neon_moe_combine4_f32
#define nx_avx2_argmax_f32 nx_neon_argmax_f32
#define nx_avx2_axpy_f32 nx_neon_axpy_f32
#define nx_avx2_axpy_f16 nx_neon_axpy_f16
#define nx_avx2_vec_add nx_neon_vec_add
#define nx_avx2_vec_scale nx_neon_vec_scale
#define nx_avx2_rmsnorm_apply nx_neon_rmsnorm_apply
#define nx_avx2_convert_f16 nx_neon_convert_f16
#define nx_avx2_convert_bf16 nx_neon_convert_bf16
#define nx_avx2_convert_i8_scaled nx_neon_convert_i8_scaled
#define nx_avx2_f32_to_f16_bulk nx_neon_f32_to_f16_bulk
#define nx_avx2_quantize_i8 nx_neon_quantize_i8
#define nx_avx2_quantize_i16 nx_neon_quantize_i16
#define nx_avx2_softmax nx_neon_softmax
#define nx_avx2_swiglu nx_neon_swiglu
#define nx_avx2_silu nx_neon_silu
#define nx_avx2_rope_apply nx_neon_rope_apply
#define nx_avx2_quant_row_dot nx_neon_quant_row_dot
#define nx_avx2_quant_row_dot_multi nx_neon_quant_row_dot_multi
#define nx_avx2_quant_row_dot_multi_i16 nx_neon_quant_row_dot_multi_i16
#define nx_avx2_quant_rows_i16 nx_neon_quant_rows_i16
#define nx_avx2_dequantize_row nx_neon_dequantize_row
#endif

float nx_scalar_dot_f32(const float *a, const float *b, size_t n);
float nx_scalar_dot_f16(const uint16_t *src, const float *x, size_t n);
float nx_scalar_dot_f16_self(const uint16_t *src, size_t n);
float nx_scalar_dot_bf16(const uint16_t *src, const float *x, size_t n);
void  nx_scalar_dot_f16_group(const uint16_t *k, const float *q, size_t dim, float *sc, int g);
void  nx_scalar_axpy_f16_group(const uint16_t *v, const float *sc, float *out, size_t dim, int g);
void  nx_scalar_dot_f32_group(const float *k, const float *q, size_t dim, float *sc, int g);
void  nx_scalar_axpy_f32_group(const float *v, const float *sc, float *out, size_t dim, int g);
void  nx_scalar_dot_i8_group(const int8_t *k, float k_scale, const float *q, size_t dim, float *sc,
                             int g);
void  nx_scalar_axpy_i8_group(const int8_t *v, float v_scale, const float *sc, float *out,
                              size_t dim, int g);
void  nx_scalar_axpy_f16_group_block(const uint16_t *v_base, size_t v_stride, const float *scores,
                                     size_t score_stride, size_t n_keys, float *out, size_t dim,
                                     int g);
void  nx_scalar_axpy_i8_group_block(const int8_t *v_base, size_t v_stride, const float *v_scales,
                                    size_t v_scale_stride, const float *scores, size_t score_stride,
                                    size_t n_keys, float *out, size_t dim, int g);
void  nx_scalar_axpy_f32_group_block(const float *v_base, size_t v_stride, const float *scores,
                                     size_t score_stride, size_t n_keys, float *out, size_t dim,
                                     int g);
void  nx_scalar_wht_f32(float *x, size_t n);
void  nx_scalar_moe_combine4_f32(float *dst, const float *s0, float w0, const float *s1, float w1,
                                 const float *s2, float w2, const float *s3, float w3, size_t n);
size_t nx_scalar_argmax_f32(const float *x, size_t n);
void  nx_scalar_axpy_f32(float *dst, const float *src, float w, size_t n);
void  nx_scalar_axpy_f16(float *dst, const uint16_t *src, float w, size_t n);
void  nx_scalar_vec_add(float *dst, const float *src, size_t n);
void  nx_scalar_vec_scale(float *dst, float scale, size_t n);
void  nx_scalar_rmsnorm_apply(float *out, const float *x, const float *weight, float scale,
                              size_t n);
void  nx_scalar_convert_f16(const uint16_t *src, float *dst, size_t n);
void  nx_scalar_convert_bf16(const uint16_t *src, float *dst, size_t n);
void  nx_scalar_convert_i8_scaled(const int8_t *src, float scale, float *dst, size_t n);
void  nx_scalar_f32_to_f16_bulk(const float *src, uint16_t *dst, size_t n);
float nx_scalar_quantize_i8(const float *src, int8_t *dst, size_t n);
float nx_scalar_quantize_i16(const float *src, int16_t *dst, size_t n);
void  nx_scalar_softmax(float *x, size_t n);
void  nx_scalar_swiglu(float *gate, const float *up, size_t n);
void  nx_scalar_silu(float *x, size_t n);
void  nx_scalar_rope_apply(float *vec, size_t head_dim, const float *cos_tab, const float *sin_tab);

void nx_quant_row_dot_multi_i16_scalar(int type, const void *src, const int16_t *xq,
                                       const float *sx, size_t n_tokens, size_t cols, float *y,
                                       size_t y_stride, bool accumulate);
void nx_quantize_q8_k_scalar(const float *src, nx_block_q8_k_act *dst, size_t n);
void nx_quantize_q8_0_padded_scalar(const float *src, size_t native_n, size_t padded_n,
                                    nx_block_q8_0_act *dst);
void nx_quant_rows_q8_scalar(int type, const void *src, size_t row_bytes, const void *xq,
                             size_t n_rows, size_t cols, float *y, const float *bias,
                             bool accumulate);
void nx_quant_gemm_q8_scalar(int type, const void *src, size_t row_bytes, const void *xq,
                             size_t x_stride_bytes, size_t n_tokens, size_t n_rows, size_t cols,
                             float *y, size_t y_stride, const float *bias, bool accumulate);
void nx_scalar_dequantize_row(int type, const void *src, float *dst, size_t n);

int nx_has_quant_kernel(int type) {
    switch (type) {
        case NX_TYPE_Q4_0:
        case NX_TYPE_Q8_0:
        case NX_TYPE_Q4_K:
        case NX_TYPE_Q5_K:
        case NX_TYPE_BF16:
        case NX_TYPE_F16:
            return nx_fast_ok();
        default:
            return 0;
    }
}

int nx_has_quant_multi_kernel(int type) {
    switch (type) {
        case NX_TYPE_Q4_0:
        case NX_TYPE_Q8_0:
        case NX_TYPE_Q4_K:
        case NX_TYPE_Q5_K:
            return nx_fast_ok();
        default:
            return 0;
    }
}

int nx_pairs_kernel_ok(int type) {
    return nx_config()->pairs_tile && nx_avx2_ok() && type == NX_TYPE_Q4_0;
}

int nx_has_q8_kernel(int type) {
    if (!nx_config()->q8_gemv || !nx_avx2_ok()) {
        return 0;
    }
    switch (type) {
        case NX_TYPE_Q4_0:
        case NX_TYPE_Q8_0:
        case NX_TYPE_Q4_K:
        case NX_TYPE_Q5_K:
            return 1;
        default:
            return 0;
    }
}

float nx_dot_f32(const float *a, const float *b, size_t n) {
    return nx_fast_ok() ? nx_avx2_dot_f32(a, b, n) : nx_scalar_dot_f32(a, b, n);
}

float nx_dot_f16(const uint16_t *src, const float *x, size_t n) {
    return nx_fast_ok() ? nx_avx2_dot_f16(src, x, n) : nx_scalar_dot_f16(src, x, n);
}

float nx_dot_f16_self(const uint16_t *src, size_t n) {
    return nx_fast_ok() ? nx_avx2_dot_f16_self(src, n) : nx_scalar_dot_f16_self(src, n);
}

float nx_dot_bf16(const uint16_t *src, const float *x, size_t n) {
    return nx_fast_ok() ? nx_avx2_dot_bf16(src, x, n) : nx_scalar_dot_bf16(src, x, n);
}

void nx_dot_f16_group(const uint16_t *k, const float *q, size_t dim, float *sc, int g) {
    if (nx_fast_ok()) {
        nx_avx2_dot_f16_group(k, q, dim, sc, g);
    } else {
        nx_scalar_dot_f16_group(k, q, dim, sc, g);
    }
}

void nx_axpy_f16_group(const uint16_t *v, const float *sc, float *out, size_t dim, int g) {
    if (nx_fast_ok()) {
        nx_avx2_axpy_f16_group(v, sc, out, dim, g);
    } else {
        nx_scalar_axpy_f16_group(v, sc, out, dim, g);
    }
}

void nx_dot_f32_group(const float *k, const float *q, size_t dim, float *sc, int g) {
    if (nx_fast_ok()) {
        nx_avx2_dot_f32_group(k, q, dim, sc, g);
    } else {
        nx_scalar_dot_f32_group(k, q, dim, sc, g);
    }
}

void nx_axpy_f32_group(const float *v, const float *sc, float *out, size_t dim, int g) {
    if (nx_fast_ok()) {
        nx_avx2_axpy_f32_group(v, sc, out, dim, g);
    } else {
        nx_scalar_axpy_f32_group(v, sc, out, dim, g);
    }
}

void nx_dot_i8_group(const int8_t *k, float k_scale, const float *q, size_t dim, float *sc, int g) {
    if (nx_fast_ok()) {
        nx_avx2_dot_i8_group(k, k_scale, q, dim, sc, g);
    } else {
        nx_scalar_dot_i8_group(k, k_scale, q, dim, sc, g);
    }
}

void nx_axpy_i8_group(const int8_t *v, float v_scale, const float *sc, float *out, size_t dim,
                      int g) {
    if (nx_fast_ok()) {
        nx_avx2_axpy_i8_group(v, v_scale, sc, out, dim, g);
    } else {
        nx_scalar_axpy_i8_group(v, v_scale, sc, out, dim, g);
    }
}

void nx_axpy_f16_group_block(const uint16_t *v_base, size_t v_stride, const float *scores,
                             size_t score_stride, size_t n_keys, float *out, size_t dim, int g) {
    if (nx_fast_ok()) {
        nx_avx2_axpy_f16_group_block(v_base, v_stride, scores, score_stride, n_keys, out, dim, g);
    } else {
        nx_scalar_axpy_f16_group_block(v_base, v_stride, scores, score_stride, n_keys, out, dim, g);
    }
}

void nx_axpy_i8_group_block(const int8_t *v_base, size_t v_stride, const float *v_scales,
                            size_t v_scale_stride, const float *scores, size_t score_stride,
                            size_t n_keys, float *out, size_t dim, int g) {
    if (nx_fast_ok()) {
        nx_avx2_axpy_i8_group_block(v_base, v_stride, v_scales, v_scale_stride, scores,
                                    score_stride, n_keys, out, dim, g);
    } else {
        nx_scalar_axpy_i8_group_block(v_base, v_stride, v_scales, v_scale_stride, scores,
                                      score_stride, n_keys, out, dim, g);
    }
}

void nx_axpy_f32_group_block(const float *v_base, size_t v_stride, const float *scores,
                             size_t score_stride, size_t n_keys, float *out, size_t dim, int g) {
    if (nx_fast_ok()) {
        nx_avx2_axpy_f32_group_block(v_base, v_stride, scores, score_stride, n_keys, out, dim, g);
    } else {
        nx_scalar_axpy_f32_group_block(v_base, v_stride, scores, score_stride, n_keys, out, dim, g);
    }
}

void nx_wht_f32(float *x, size_t n) {
    if (nx_fast_ok()) {
        nx_avx2_wht_f32(x, n);
    } else {
        nx_scalar_wht_f32(x, n);
    }
}

void nx_moe_combine4_f32(float *dst, const float *s0, float w0, const float *s1, float w1,
                         const float *s2, float w2, const float *s3, float w3, size_t n) {
    if (nx_fast_ok()) {
        nx_avx2_moe_combine4_f32(dst, s0, w0, s1, w1, s2, w2, s3, w3, n);
    } else {
        nx_scalar_moe_combine4_f32(dst, s0, w0, s1, w1, s2, w2, s3, w3, n);
    }
}

size_t nx_argmax_f32(const float *x, size_t n) {
    return nx_fast_ok() ? nx_avx2_argmax_f32(x, n) : nx_scalar_argmax_f32(x, n);
}

void nx_axpy_f32(float *dst, const float *src, float w, size_t n) {
    if (nx_fast_ok()) {
        nx_avx2_axpy_f32(dst, src, w, n);
    } else {
        nx_scalar_axpy_f32(dst, src, w, n);
    }
}

void nx_axpy_f16(float *dst, const uint16_t *src, float w, size_t n) {
    if (nx_fast_ok()) {
        nx_avx2_axpy_f16(dst, src, w, n);
    } else {
        nx_scalar_axpy_f16(dst, src, w, n);
    }
}

void nx_vec_add(float *dst, const float *src, size_t n) {
    if (nx_fast_ok()) {
        nx_avx2_vec_add(dst, src, n);
    } else {
        nx_scalar_vec_add(dst, src, n);
    }
}

void nx_vec_scale(float *dst, float scale, size_t n) {
    if (nx_fast_ok()) {
        nx_avx2_vec_scale(dst, scale, n);
    } else {
        nx_scalar_vec_scale(dst, scale, n);
    }
}

void nx_rmsnorm_apply(float *out, const float *x, const float *weight, float scale, size_t n) {
    if (nx_fast_ok()) {
        nx_avx2_rmsnorm_apply(out, x, weight, scale, n);
    } else {
        nx_scalar_rmsnorm_apply(out, x, weight, scale, n);
    }
}

void nx_convert_f16(const uint16_t *src, float *dst, size_t n) {
    if (nx_fast_ok()) {
        nx_avx2_convert_f16(src, dst, n);
    } else {
        nx_scalar_convert_f16(src, dst, n);
    }
}

void nx_convert_bf16(const uint16_t *src, float *dst, size_t n) {
    if (nx_fast_ok()) {
        nx_avx2_convert_bf16(src, dst, n);
    } else {
        nx_scalar_convert_bf16(src, dst, n);
    }
}

void nx_convert_i8_scaled(const int8_t *src, float scale, float *dst, size_t n) {
    if (nx_fast_ok()) {
        nx_avx2_convert_i8_scaled(src, scale, dst, n);
    } else {
        nx_scalar_convert_i8_scaled(src, scale, dst, n);
    }
}

void nx_f32_to_f16_bulk(const float *src, uint16_t *dst, size_t n) {
    if (nx_fast_ok()) {
        nx_avx2_f32_to_f16_bulk(src, dst, n);
    } else {
        nx_scalar_f32_to_f16_bulk(src, dst, n);
    }
}

float nx_quantize_i8(const float *src, int8_t *dst, size_t n) {
    return nx_fast_ok() ? nx_avx2_quantize_i8(src, dst, n) : nx_scalar_quantize_i8(src, dst, n);
}

float nx_quantize_i16(const float *src, int16_t *dst, size_t n) {
    return nx_fast_ok() ? nx_avx2_quantize_i16(src, dst, n) : nx_scalar_quantize_i16(src, dst, n);
}

void nx_softmax(float *x, size_t n) {
    if (n == 0) {
        return;
    }
    if (nx_fast_ok()) {
        nx_avx2_softmax(x, n);
    } else {
        nx_scalar_softmax(x, n);
    }
}

void nx_softmax_ref(float *x, size_t n) {
    nx_scalar_softmax(x, n);
}

void nx_swiglu(float *gate, const float *up, size_t n) {
    if (nx_fast_ok()) {
        nx_avx2_swiglu(gate, up, n);
    } else {
        nx_scalar_swiglu(gate, up, n);
    }
}

void nx_swiglu_ref(float *gate, const float *up, size_t n) {
    nx_scalar_swiglu(gate, up, n);
}

void nx_silu(float *x, size_t n) {
    if (nx_fast_ok()) {
        nx_avx2_silu(x, n);
    } else {
        nx_scalar_silu(x, n);
    }
}

void nx_silu_ref(float *x, size_t n) {
    nx_scalar_silu(x, n);
}

void nx_rope_apply(float *vec, size_t head_dim, const float *cos_tab, const float *sin_tab) {
    if (nx_fast_ok()) {
        nx_avx2_rope_apply(vec, head_dim, cos_tab, sin_tab);
    } else {
        nx_scalar_rope_apply(vec, head_dim, cos_tab, sin_tab);
    }
}

void nx_rope_apply_ref(float *vec, size_t head_dim, const float *cos_tab, const float *sin_tab) {
    nx_scalar_rope_apply(vec, head_dim, cos_tab, sin_tab);
}

void nx_prefetch(const void *p) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void)p;
#endif
}

float nx_quant_row_dot(int type, const void *src, const float *x, size_t n) {
    if (nx_fast_ok()) {
        return nx_avx2_quant_row_dot(type, src, x, n);
    }
    float tmp[NX_QK_K];
    const int block = nx_type_block(type);
    const size_t bsize = nx_type_size(type);
    if (block <= 0) {
        return 0.0f;
    }
    const uint8_t *p = (const uint8_t *)src;
    float acc = 0.0f;
    size_t off = 0;
    while (off < n) {
        const int got = nx_dequant_block(type, p, tmp);
        if (got <= 0) {
            break;
        }
        acc += nx_dot_f32(tmp, x + off, (size_t)got);
        off += (size_t)got;
        p += bsize;
    }
    return acc;
}

void nx_quant_row_dot_multi(int type, const void *src, const float *x, size_t n_tokens,
                            size_t cols, float *y, size_t y_stride) {
    if (nx_fast_ok()) {
        nx_avx2_quant_row_dot_multi(type, src, x, n_tokens, cols, y, y_stride);
        return;
    }
    float tmp[NX_QK_K];
    const int block = nx_type_block(type);
    if (block <= 0) {
        return;
    }
    for (size_t t = 0; t < n_tokens; t++) {
        y[t * y_stride] = 0.0f;
    }
    const size_t bsize = nx_type_size(type);
    const uint8_t *p = (const uint8_t *)src;
    size_t off = 0;
    while (off < cols) {
        const int got = nx_dequant_block(type, p, tmp);
        if (got <= 0) {
            break;
        }
        for (size_t t = 0; t < n_tokens; t++) {
            y[t * y_stride] += nx_dot_f32(tmp, x + t * cols + off, (size_t)got);
        }
        off += (size_t)got;
        p += bsize;
    }
}

void nx_quant_row_dot_multi_i16(int type, const void *src, const int16_t *xq, const float *sx,
                                size_t n_tokens, size_t cols, float *y, size_t y_stride,
                                bool accumulate) {
    if (nx_fast_ok()) {
        nx_avx2_quant_row_dot_multi_i16(type, src, xq, sx, n_tokens, cols, y, y_stride,
                                        accumulate);
        return;
    }
    nx_quant_row_dot_multi_i16_scalar(type, src, xq, sx, n_tokens, cols, y, y_stride, accumulate);
}

void nx_quant_rows_i16(int type, const void *src, const int16_t *xq, float scale, size_t n_rows,
                       size_t cols, float *y, bool accumulate) {
    if (nx_fast_ok() && nx_has_quant_kernel(type)) {
        nx_avx2_quant_rows_i16(type, src, xq, scale, n_rows, cols, y, accumulate);
        return;
    }
    const int block = nx_type_block(type);
    if (block <= 0) {
        return;
    }
    const size_t row_bytes = nx_type_size(type) * (cols / (size_t)block);
    for (size_t r = 0; r < n_rows; r++) {
        nx_quant_row_dot_multi_i16(type, (const uint8_t *)src + r * row_bytes, xq, &scale, 1, cols,
                                   y + r, 1, accumulate);
    }
}

void nx_quant_pairs_i16(int type, const void *src, const int16_t *xp, size_t pair_stride,
                        const int16_t *xq, const float *sx, size_t n_pairs, size_t cols, float *y,
                        size_t y_stride, bool accumulate) {
#if NX_HAVE_AVX2_TUS
    if (nx_avx2_ok() && type == NX_TYPE_Q4_0 && n_pairs >= 1) {
        nx_avx2_quant_pairs_i16(type, src, xp, pair_stride, sx, n_pairs, cols, y, y_stride,
                                accumulate);
        return;
    }
#endif
    for (size_t b = 0; b < n_pairs; b++) {
        for (size_t k = 0; k < 2; k++) {
            const size_t ti = 2 * b + k;
            nx_quant_row_dot_multi_i16(type, src, xq + ti * cols, sx + ti, 1, cols,
                                       y + ti * y_stride, y_stride, accumulate);
        }
    }
}

bool nx_quant_pairs_rows_i16(int type, const void *src, size_t row_bytes, const int16_t *xp,
                             size_t pair_stride, const float *sx, size_t n_rows, size_t cols,
                             float *y, size_t y_stride, bool accumulate) {
    if (!nx_avx2_ok() || type != NX_TYPE_Q4_0) {
        return false;
    }
#if NX_HAVE_AVX2_TUS
    return nx_avx2_quant_pairs_rows_i16(type, src, row_bytes, xp, pair_stride, sx, n_rows, cols, y,
                                        y_stride, accumulate);
#else
    return false;
#endif
}

void nx_quantize_q8_k(const float *src, nx_block_q8_k_act *dst, size_t n) {
#if NX_HAVE_AVX2_TUS
    if (nx_avx2_ok()) {
        nx_avx2_quantize_q8_k(src, dst, n);
        return;
    }
#endif
    nx_quantize_q8_k_scalar(src, dst, n);
}

void nx_quantize_q8_0_padded(const float *src, size_t native_n, size_t padded_n,
                             nx_block_q8_0_act *dst) {
#if NX_HAVE_AVX2_TUS
    if (nx_avx2_ok()) {
        nx_avx2_quantize_q8_0_padded(src, native_n, padded_n, dst);
        return;
    }
#endif
    nx_quantize_q8_0_padded_scalar(src, native_n, padded_n, dst);
}

void nx_quant_rows_q8(int type, const void *src, size_t row_bytes, const void *xq, size_t n_rows,
                      size_t cols, float *y, const float *bias, bool accumulate) {
#if NX_HAVE_AVX2_TUS
    if (nx_avx2_ok() &&
        (type == NX_TYPE_Q4_0 || type == NX_TYPE_Q8_0 || type == NX_TYPE_Q4_K ||
         type == NX_TYPE_Q5_K)) {
        nx_avx2_quant_rows_q8(type, src, row_bytes, xq, n_rows, cols, y, bias, accumulate);
        return;
    }
#endif
    nx_quant_rows_q8_scalar(type, src, row_bytes, xq, n_rows, cols, y, bias, accumulate);
}

void nx_quant_gemm_q8(int type, const void *src, size_t row_bytes, const void *xq,
                      size_t x_stride_bytes, size_t n_tokens, size_t n_rows, size_t cols,
                      float *y, size_t y_stride, const float *bias, bool accumulate) {
#if NX_HAVE_AVX2_TUS
    if (nx_avx2_ok() &&
        (type == NX_TYPE_Q4_0 || type == NX_TYPE_Q8_0 || type == NX_TYPE_Q4_K ||
         type == NX_TYPE_Q5_K)) {
        nx_avx2_quant_gemm_q8(type, src, row_bytes, xq, x_stride_bytes, n_tokens, n_rows, cols, y,
                              y_stride, bias, accumulate);
        return;
    }
#endif
    nx_quant_gemm_q8_scalar(type, src, row_bytes, xq, x_stride_bytes, n_tokens, n_rows, cols, y,
                            y_stride, bias, accumulate);
}

void nx_dequantize_row(int type, const void *src, float *dst, size_t n) {
    if (src == NULL || dst == NULL || n == 0) {
        return;
    }
    if (nx_fast_ok() && nx_avx2_dequantize_row(type, src, dst, n)) {
        return;
    }
    nx_scalar_dequantize_row(type, src, dst, n);
}
