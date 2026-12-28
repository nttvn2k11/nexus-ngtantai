#ifndef NX_INTERNAL_H
#define NX_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "nx_core.h"

#if defined(__cplusplus)
#define NX_RESTRICT
#else
#define NX_RESTRICT restrict
#endif

void nx_set_avx2(int on);

void nx_set_neon(int on);

float nx_avx2_dot_f32(const float *a, const float *b, size_t n);
float nx_avx2_dot_f16(const uint16_t *src, const float *x, size_t n);
float nx_avx2_dot_f16_self(const uint16_t *src, size_t n);
float nx_avx2_dot_bf16(const uint16_t *src, const float *x, size_t n);
void  nx_avx2_dot_f16_group(const uint16_t *k, const float *q, size_t dim, float *sc, int g);
void  nx_avx2_axpy_f16_group(const uint16_t *v, const float *sc, float *out, size_t dim, int g);
void  nx_avx2_dot_f32_group(const float *k, const float *q, size_t dim, float *sc, int g);
void  nx_avx2_axpy_f32_group(const float *v, const float *sc, float *out, size_t dim, int g);
void  nx_avx2_dot_i8_group(const int8_t *k, float k_scale, const float *q, size_t dim, float *sc, int g);
void  nx_avx2_axpy_i8_group(const int8_t *v, float v_scale, const float *sc, float *out, size_t dim, int g);
void  nx_avx2_axpy_f16_group_block(const uint16_t *v_base, size_t v_stride, const float *scores,
                                   size_t score_stride, size_t n_keys, float *out, size_t dim, int g);
void  nx_avx2_axpy_i8_group_block(const int8_t *v_base, size_t v_stride, const float *v_scales,
                                  size_t v_scale_stride, const float *scores, size_t score_stride,
                                  size_t n_keys, float *out, size_t dim, int g);
void  nx_avx2_axpy_f32_group_block(const float *v_base, size_t v_stride, const float *scores,
                                   size_t score_stride, size_t n_keys, float *out, size_t dim, int g);
void  nx_avx2_wht_f32(float *x, size_t n);
void  nx_avx2_moe_combine4_f32(float *dst, const float *s0, float w0, const float *s1, float w1,
                               const float *s2, float w2, const float *s3, float w3, size_t n);
size_t nx_avx2_argmax_f32(const float *x, size_t n);
void  nx_avx2_axpy_f32(float *dst, const float *src, float w, size_t n);
void  nx_avx2_axpy_f16(float *dst, const uint16_t *src, float w, size_t n);
void  nx_avx2_vec_add(float *dst, const float *src, size_t n);
void  nx_avx2_vec_scale(float *dst, float scale, size_t n);
void  nx_avx2_rmsnorm_apply(float *out, const float *x, const float *weight, float scale, size_t n);
void  nx_avx2_convert_f16(const uint16_t *src, float *dst, size_t n);
void  nx_avx2_convert_bf16(const uint16_t *src, float *dst, size_t n);
void  nx_avx2_convert_i8_scaled(const int8_t *src, float scale, float *dst, size_t n);
void  nx_avx2_f32_to_f16_bulk(const float *src, uint16_t *dst, size_t n);
float nx_avx2_quantize_i8(const float *src, int8_t *dst, size_t n);
float nx_avx2_quantize_i16(const float *src, int16_t *dst, size_t n);
void  nx_avx2_softmax(float *x, size_t n);
void  nx_avx2_swiglu(float *gate, const float *up, size_t n);
void  nx_avx2_silu(float *x, size_t n);
void  nx_avx2_rope_apply(float *vec, size_t head_dim, const float *cos_tab, const float *sin_tab);

float nx_avx2_quant_row_dot(int type, const void *src, const float *x, size_t n);

void nx_avx2_quant_row_dot_multi(int type, const void *src, const float *x, size_t n_tokens,
                                 size_t cols, float *y, size_t y_stride);

void nx_avx2_quant_row_dot_multi_i16(int type, const void *src, const int16_t *xq,
                                     const float *sx, size_t n_tokens, size_t cols, float *y,
                                     size_t y_stride, bool accumulate);

void nx_avx2_quant_rows_i16(int type, const void *src, const int16_t *xq, float scale,
                            size_t n_rows, size_t cols, float *y, bool accumulate);

void nx_avx2_quant_pairs_i16(int type, const void *src, const int16_t *xp, size_t pair_stride,
                             const float *sx, size_t n_pairs, size_t cols, float *y,
                             size_t y_stride, bool accumulate);

bool nx_avx2_quant_pairs_rows_i16(int type, const void *src, size_t row_bytes, const int16_t *xp,
                                  size_t pair_stride, const float *sx, size_t n_rows, size_t cols,
                                  float *y, size_t y_stride, bool accumulate);

void nx_avx2_quantize_q8_k(const float *src, nx_block_q8_k_act *dst, size_t n);
void nx_avx2_quantize_q8_0_padded(const float *src, size_t native_n, size_t padded_n,
                                  nx_block_q8_0_act *dst);
void nx_avx2_quant_rows_q8(int type, const void *src, size_t row_bytes, const void *xq,
                           size_t n_rows, size_t cols, float *y, const float *bias,
                           bool accumulate);
void nx_avx2_quant_gemm_q8(int type, const void *src, size_t row_bytes, const void *xq,
                           size_t x_stride_bytes, size_t n_tokens, size_t n_rows, size_t cols,
                           float *y, size_t y_stride, const float *bias, bool accumulate);
bool nx_avx2_dequantize_row(int type, const void *src, float *dst, size_t n);

#if defined(__aarch64__)

float nx_neon_dot_f32(const float *a, const float *b, size_t n);
float nx_neon_dot_f16(const uint16_t *src, const float *x, size_t n);
float nx_neon_dot_f16_self(const uint16_t *src, size_t n);
float nx_neon_dot_bf16(const uint16_t *src, const float *x, size_t n);
void  nx_neon_dot_f16_group(const uint16_t *k, const float *q, size_t dim, float *sc, int g);
void  nx_neon_axpy_f16_group(const uint16_t *v, const float *sc, float *out, size_t dim, int g);
void  nx_neon_dot_f32_group(const float *k, const float *q, size_t dim, float *sc, int g);
void  nx_neon_axpy_f32_group(const float *v, const float *sc, float *out, size_t dim, int g);
void  nx_neon_dot_i8_group(const int8_t *k, float k_scale, const float *q, size_t dim, float *sc, int g);
void  nx_neon_axpy_i8_group(const int8_t *v, float v_scale, const float *sc, float *out, size_t dim, int g);
void  nx_neon_axpy_f16_group_block(const uint16_t *v_base, size_t v_stride, const float *scores,
                                   size_t score_stride, size_t n_keys, float *out, size_t dim, int g);
void  nx_neon_axpy_i8_group_block(const int8_t *v_base, size_t v_stride, const float *v_scales,
                                  size_t v_scale_stride, const float *scores, size_t score_stride,
                                  size_t n_keys, float *out, size_t dim, int g);
void  nx_neon_axpy_f32_group_block(const float *v_base, size_t v_stride, const float *scores,
                                   size_t score_stride, size_t n_keys, float *out, size_t dim, int g);
void  nx_neon_wht_f32(float *x, size_t n);
void  nx_neon_moe_combine4_f32(float *dst, const float *s0, float w0, const float *s1, float w1,
                               const float *s2, float w2, const float *s3, float w3, size_t n);
size_t nx_neon_argmax_f32(const float *x, size_t n);
void  nx_neon_axpy_f32(float *dst, const float *src, float w, size_t n);
void  nx_neon_axpy_f16(float *dst, const uint16_t *src, float w, size_t n);
void  nx_neon_vec_add(float *dst, const float *src, size_t n);
void  nx_neon_vec_scale(float *dst, float scale, size_t n);
void  nx_neon_rmsnorm_apply(float *out, const float *x, const float *weight, float scale, size_t n);
void  nx_neon_convert_f16(const uint16_t *src, float *dst, size_t n);
void  nx_neon_convert_bf16(const uint16_t *src, float *dst, size_t n);
void  nx_neon_convert_i8_scaled(const int8_t *src, float scale, float *dst, size_t n);
void  nx_neon_f32_to_f16_bulk(const float *src, uint16_t *dst, size_t n);
float nx_neon_quantize_i8(const float *src, int8_t *dst, size_t n);
float nx_neon_quantize_i16(const float *src, int16_t *dst, size_t n);
void  nx_neon_softmax(float *x, size_t n);
void  nx_neon_swiglu(float *gate, const float *up, size_t n);
void  nx_neon_silu(float *x, size_t n);
void  nx_neon_rope_apply(float *vec, size_t head_dim, const float *cos_tab, const float *sin_tab);

float nx_neon_quant_row_dot(int type, const void *src, const float *x, size_t n);
void  nx_neon_quant_row_dot_multi(int type, const void *src, const float *x, size_t n_tokens,
                                  size_t cols, float *y, size_t y_stride);
void  nx_neon_quant_row_dot_multi_i16(int type, const void *src, const int16_t *xq,
                                      const float *sx, size_t n_tokens, size_t cols, float *y,
                                      size_t y_stride, bool accumulate);
void  nx_neon_quant_rows_i16(int type, const void *src, const int16_t *xq, float scale,
                             size_t n_rows, size_t cols, float *y, bool accumulate);
bool  nx_neon_dequantize_row(int type, const void *src, float *dst, size_t n);

#endif

#endif
