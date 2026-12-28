#ifndef NX_CORE_H
#define NX_CORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum nx_type {
    NX_TYPE_F32   = 0,
    NX_TYPE_F16   = 1,
    NX_TYPE_Q4_0  = 2,
    NX_TYPE_Q4_1  = 3,
    NX_TYPE_Q5_0  = 6,
    NX_TYPE_Q5_1  = 7,
    NX_TYPE_Q8_0  = 8,
    NX_TYPE_Q8_1  = 9,
    NX_TYPE_Q2_K  = 10,
    NX_TYPE_Q3_K  = 11,
    NX_TYPE_Q4_K  = 12,
    NX_TYPE_Q5_K  = 13,
    NX_TYPE_Q6_K  = 14,
    NX_TYPE_Q8_K  = 15,
    NX_TYPE_BF16  = 30,
    NX_TYPE_Q4_0T = 31,
    NX_TYPE_Q8_0T = 32,

    NX_TYPE_COUNT = 33
};

#define NX_QK4_0 32
#define NX_QK8_0 32
#define NX_QK_K 256

typedef struct {
    uint16_t d;
    uint8_t qs[NX_QK4_0 / 2];
} nx_block_q4_0;

typedef struct {
    uint16_t d;
    uint16_t m;
    uint8_t qs[NX_QK4_0 / 2];
} nx_block_q4_1;

typedef struct {
    uint16_t d;
    uint8_t qh[4];
    uint8_t qs[NX_QK4_0 / 2];
} nx_block_q5_0;

typedef struct {
    uint16_t d;
    uint16_t m;
    uint8_t qh[4];
    uint8_t qs[NX_QK4_0 / 2];
} nx_block_q5_1;

typedef struct {
    uint16_t d;
    int8_t qs[NX_QK8_0];
} nx_block_q8_0;

#define NX_QK_K_SCALE_SIZE 12

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[NX_QK_K_SCALE_SIZE];
    uint8_t qs[NX_QK_K / 2];
} nx_block_q4_K;

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[NX_QK_K_SCALE_SIZE];
    uint8_t qh[NX_QK_K / 8];
    uint8_t qs[NX_QK_K / 2];
} nx_block_q5_K;

typedef struct {
    int8_t  qs[NX_QK_K];
    int16_t bsums[8];
    float   d;
    float   _pad[3];
} nx_block_q8_k_act;

typedef struct {
    int8_t  qs[NX_QK4_0];
    float   d;
    float   d_sum8;
} nx_block_q8_0_act;

typedef struct {
    int      avx2;
    int      row_tile;
    int      pair_row_tile;
    int      prefetch_bytes;
    int      pairs_tile;
    int      q8_gemv;
    int      neon;
} nx_cpu_config;

void nx_init(void);

const nx_cpu_config *nx_config(void);

int nx_avx2_ok(void);

int nx_neon_ok(void);

void nx_reload_config(void);

size_t nx_type_size(int type);
int nx_type_block(int type);
int nx_type_is_quant(int type);

int nx_has_quant_kernel(int type);
int nx_has_quant_multi_kernel(int type);
int nx_pairs_kernel_ok(int type);
int nx_has_q8_kernel(int type);

float   nx_fp16_to_fp32(uint16_t h);
uint16_t nx_fp32_to_fp16(float f);
float   nx_bf16_to_fp32(uint16_t h);
uint16_t nx_fp32_to_bf16(float f);

int nx_dequant_block(int type, const void *src, float *dst);

void nx_dequantize_row(int type, const void *src, float *dst, size_t n);

void nx_dequantize_tensor(int type, const void *src, size_t cols, size_t rows, float *dst);

float nx_dot_f32(const float *a, const float *b, size_t n);
float nx_dot_f16(const uint16_t *src, const float *x, size_t n);
float nx_dot_f16_self(const uint16_t *src, size_t n);
float nx_dot_bf16(const uint16_t *src, const float *x, size_t n);

void nx_dot_f16_group(const uint16_t *k, const float *q, size_t dim, float *sc, int g);

void nx_axpy_f16_group(const uint16_t *v, const float *sc, float *out, size_t dim, int g);

void nx_dot_f32_group(const float *k, const float *q, size_t dim, float *sc, int g);
void nx_axpy_f32_group(const float *v, const float *sc, float *out, size_t dim, int g);
void nx_dot_i8_group(const int8_t *k, float k_scale, const float *q, size_t dim, float *sc, int g);
void nx_axpy_i8_group(const int8_t *v, float v_scale, const float *sc, float *out, size_t dim, int g);

void nx_axpy_f16_group_block(const uint16_t *v_base, size_t v_stride, const float *scores,
                             size_t score_stride, size_t n_keys, float *out, size_t dim, int g);
void nx_axpy_i8_group_block(const int8_t *v_base, size_t v_stride, const float *v_scales,
                            size_t v_scale_stride, const float *scores, size_t score_stride,
                            size_t n_keys, float *out, size_t dim, int g);
void nx_axpy_f32_group_block(const float *v_base, size_t v_stride, const float *scores,
                             size_t score_stride, size_t n_keys, float *out, size_t dim, int g);

void nx_wht_f32(float *x, size_t n);

void nx_moe_combine4_f32(float *dst, const float *s0, float w0, const float *s1, float w1,
                         const float *s2, float w2, const float *s3, float w3, size_t n);

size_t nx_argmax_f32(const float *x, size_t n);

void nx_axpy_f32(float *dst, const float *src, float w, size_t n);
void nx_axpy_f16(float *dst, const uint16_t *src, float w, size_t n);
void nx_vec_add(float *dst, const float *src, size_t n);
void nx_vec_scale(float *dst, float scale, size_t n);
void nx_rmsnorm_apply(float *out, const float *x, const float *weight, float scale, size_t n);
void nx_convert_f16(const uint16_t *src, float *dst, size_t n);
void nx_convert_bf16(const uint16_t *src, float *dst, size_t n);
void nx_convert_i8_scaled(const int8_t *src, float scale, float *dst, size_t n);
void nx_f32_to_f16_bulk(const float *src, uint16_t *dst, size_t n);

float nx_quantize_i8(const float *src, int8_t *dst, size_t n);
float nx_quantize_i16(const float *src, int16_t *dst, size_t n);

void nx_softmax(float *x, size_t n);
void nx_swiglu(float *gate, const float *up, size_t n);
void nx_silu(float *x, size_t n);
void nx_rope_apply(float *vec, size_t head_dim, const float *cos_tab, const float *sin_tab);

void nx_rope_inv_freq(float *inv_freq, size_t head_dim, float theta);
void nx_rope_precompute(float *cos_out, float *sin_out, size_t head_dim, size_t position,
                        float theta);
void nx_rope_precompute_cached(float *cos_out, float *sin_out, const float *inv_freq, size_t n,
                               size_t position);

void nx_softmax_ref(float *x, size_t n);
void nx_swiglu_ref(float *gate, const float *up, size_t n);
void nx_silu_ref(float *x, size_t n);
void nx_rope_apply_ref(float *vec, size_t head_dim, const float *cos_tab, const float *sin_tab);

void nx_pack_pairs_i16(const int16_t *xq, size_t n_tokens, size_t cols, int16_t *xp);

float nx_quant_row_dot(int type, const void *src, const float *x, size_t n);

void nx_quant_row_dot_multi(int type, const void *src, const float *x, size_t n_tokens,
                            size_t cols, float *y, size_t y_stride);

void nx_quant_row_dot_multi_i16(int type, const void *src, const int16_t *xq, const float *sx,
                                size_t n_tokens, size_t cols, float *y, size_t y_stride,
                                bool accumulate);

void nx_quant_rows_i16(int type, const void *src, const int16_t *xq, float scale, size_t n_rows,
                       size_t cols, float *y, bool accumulate);

void nx_quant_pairs_i16(int type, const void *src, const int16_t *xp, size_t pair_stride,
                        const int16_t *xq, const float *sx, size_t n_pairs, size_t cols,
                        float *y, size_t y_stride, bool accumulate);

bool nx_quant_pairs_rows_i16(int type, const void *src, size_t row_bytes, const int16_t *xp,
                             size_t pair_stride, const float *sx, size_t n_rows, size_t cols,
                             float *y, size_t y_stride, bool accumulate);

void nx_quantize_q8_k(const float *src, nx_block_q8_k_act *dst, size_t n);
void nx_quantize_q8_0_padded(const float *src, size_t native_n, size_t padded_n,
                             nx_block_q8_0_act *dst);

void nx_quant_rows_q8(int type, const void *src, size_t row_bytes, const void *xq,
                      size_t n_rows, size_t cols, float *y, const float *bias, bool accumulate);

void nx_quant_gemm_q8(int type, const void *src, size_t row_bytes, const void *xq,
                      size_t x_stride_bytes, size_t n_tokens, size_t n_rows, size_t cols,
                      float *y, size_t y_stride, const float *bias, bool accumulate);

float nx_row_dot(int type, const void *src, const float *x, size_t n, float *tmp);
void  nx_row_dot_multi(int type, const void *src, const float *x, size_t n_tokens, size_t cols,
                       float *y, size_t y_stride, float *tmp);

void nx_prefetch(const void *p);

#ifdef __cplusplus
}
#endif

#endif
