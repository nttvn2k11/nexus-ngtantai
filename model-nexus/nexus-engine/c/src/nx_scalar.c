#include "nx_core.h"

#include <math.h>
#include <string.h>

float nx_scalar_dot_f32(const float *a, const float *b, size_t n) {
    float acc = 0.0f;
    for (size_t i = 0; i < n; i++) {
        acc += a[i] * b[i];
    }
    return acc;
}

float nx_scalar_dot_f16(const uint16_t *src, const float *x, size_t n) {
    float acc = 0.0f;
    for (size_t i = 0; i < n; i++) {
        acc += nx_fp16_to_fp32(src[i]) * x[i];
    }
    return acc;
}

float nx_scalar_dot_f16_self(const uint16_t *src, size_t n) {
    float acc = 0.0f;
    for (size_t i = 0; i < n; i++) {
        const float v = nx_fp16_to_fp32(src[i]);
        acc += v * v;
    }
    return acc;
}

float nx_scalar_dot_bf16(const uint16_t *src, const float *x, size_t n) {
    float acc = 0.0f;
    for (size_t i = 0; i < n; i++) {
        acc += nx_bf16_to_fp32(src[i]) * x[i];
    }
    return acc;
}

void nx_scalar_dot_f16_group(const uint16_t *k, const float *q, size_t dim, float *sc, int g) {
    for (int h = 0; h < g; h++) {
        sc[h] = nx_scalar_dot_f16(k, q + (size_t)h * dim, dim);
    }
}

void nx_scalar_axpy_f16_group(const uint16_t *v, const float *sc, float *out, size_t dim, int g) {
    for (int h = 0; h < g; h++) {
        float *o = out + (size_t)h * dim;
        const float w = sc[h];
        for (size_t i = 0; i < dim; i++) {
            o[i] += w * nx_fp16_to_fp32(v[i]);
        }
    }
}

void nx_scalar_dot_f32_group(const float *k, const float *q, size_t dim, float *sc, int g) {
    for (int h = 0; h < g; h++) {
        sc[h] = nx_scalar_dot_f32(k, q + (size_t)h * dim, dim);
    }
}

void nx_scalar_axpy_f32_group(const float *v, const float *sc, float *out, size_t dim, int g) {
    for (int h = 0; h < g; h++) {
        float *o = out + (size_t)h * dim;
        const float w = sc[h];
        for (size_t i = 0; i < dim; i++) {
            o[i] += w * v[i];
        }
    }
}

void nx_scalar_dot_i8_group(const int8_t *k, float k_scale, const float *q, size_t dim, float *sc,
                            int g) {
    for (int h = 0; h < g; h++) {
        const float *qh = q + (size_t)h * dim;
        float acc = 0.0f;
        for (size_t i = 0; i < dim; i++) {
            acc += (float)k[i] * qh[i];
        }
        sc[h] = acc * k_scale;
    }
}

void nx_scalar_axpy_i8_group(const int8_t *v, float v_scale, const float *sc, float *out,
                             size_t dim, int g) {
    for (int h = 0; h < g; h++) {
        float *o = out + (size_t)h * dim;
        const float w = sc[h] * v_scale;
        for (size_t i = 0; i < dim; i++) {
            o[i] += w * (float)v[i];
        }
    }
}

void nx_scalar_axpy_f16_group_block(const uint16_t *v_base, size_t v_stride, const float *scores,
                                    size_t score_stride, size_t n_keys, float *out, size_t dim,
                                    int g) {
    for (size_t k = 0; k < n_keys; k++) {
        const uint16_t *vp = v_base + k * v_stride;
        for (int h = 0; h < g; h++) {
            float *o = out + (size_t)h * dim;
            const float w = scores[(size_t)h * score_stride + k];
            for (size_t i = 0; i < dim; i++) {
                o[i] += w * nx_fp16_to_fp32(vp[i]);
            }
        }
    }
}

void nx_scalar_axpy_i8_group_block(const int8_t *v_base, size_t v_stride, const float *v_scales,
                                   size_t v_scale_stride, const float *scores, size_t score_stride,
                                   size_t n_keys, float *out, size_t dim, int g) {
    for (size_t k = 0; k < n_keys; k++) {
        const int8_t *vp = v_base + k * v_stride;
        const float vs = v_scales[k * v_scale_stride];
        for (int h = 0; h < g; h++) {
            float *o = out + (size_t)h * dim;
            const float w = scores[(size_t)h * score_stride + k] * vs;
            for (size_t i = 0; i < dim; i++) {
                o[i] += w * (float)vp[i];
            }
        }
    }
}

void nx_scalar_axpy_f32_group_block(const float *v_base, size_t v_stride, const float *scores,
                                    size_t score_stride, size_t n_keys, float *out, size_t dim,
                                    int g) {
    for (size_t k = 0; k < n_keys; k++) {
        const float *vp = v_base + k * v_stride;
        for (int h = 0; h < g; h++) {
            float *o = out + (size_t)h * dim;
            const float w = scores[(size_t)h * score_stride + k];
            for (size_t i = 0; i < dim; i++) {
                o[i] += w * vp[i];
            }
        }
    }
}

void nx_scalar_wht_f32(float *x, size_t n) {
    const size_t block = n & (~n + 1u);
    if (block <= 1) {
        return;
    }
    const float scale = 1.0f / sqrtf((float)block);
    for (size_t base = 0; base + block <= n; base += block) {
        float *chunk = x + base;
        for (size_t step = 1; step < block; step <<= 1) {
            const size_t stride = step << 1;
            for (size_t i = 0; i < block; i += stride) {
                for (size_t j = 0; j < step; j++) {
                    const float a = chunk[i + j];
                    const float b = chunk[i + j + step];
                    chunk[i + j] = a + b;
                    chunk[i + j + step] = a - b;
                }
            }
        }
        for (size_t i = 0; i < block; i++) {
            chunk[i] *= scale;
        }
    }
}

void nx_scalar_moe_combine4_f32(float *dst, const float *s0, float w0, const float *s1, float w1,
                                const float *s2, float w2, const float *s3, float w3, size_t n) {
    for (size_t i = 0; i < n; i++) {
        dst[i] += w0 * s0[i] + w1 * s1[i] + w2 * s2[i] + w3 * s3[i];
    }
}

size_t nx_scalar_argmax_f32(const float *x, size_t n) {
    if (n == 0) {
        return 0;
    }
    size_t best = 0;
    float bestv = x[0];
    for (size_t i = 1; i < n; i++) {
        if (x[i] > bestv) {
            bestv = x[i];
            best = i;
        }
    }
    return best;
}

void nx_scalar_axpy_f32(float *dst, const float *src, float w, size_t n) {
    for (size_t i = 0; i < n; i++) {
        dst[i] += w * src[i];
    }
}

void nx_scalar_axpy_f16(float *dst, const uint16_t *src, float w, size_t n) {
    for (size_t i = 0; i < n; i++) {
        dst[i] += w * nx_fp16_to_fp32(src[i]);
    }
}

void nx_scalar_vec_add(float *dst, const float *src, size_t n) {
    for (size_t i = 0; i < n; i++) {
        dst[i] += src[i];
    }
}

void nx_scalar_vec_scale(float *dst, float scale, size_t n) {
    for (size_t i = 0; i < n; i++) {
        dst[i] *= scale;
    }
}

void nx_scalar_rmsnorm_apply(float *out, const float *x, const float *weight, float scale,
                             size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = x[i] * scale * weight[i];
    }
}

void nx_scalar_convert_f16(const uint16_t *src, float *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        dst[i] = nx_fp16_to_fp32(src[i]);
    }
}

void nx_scalar_convert_bf16(const uint16_t *src, float *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        dst[i] = nx_bf16_to_fp32(src[i]);
    }
}

void nx_scalar_convert_i8_scaled(const int8_t *src, float scale, float *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        dst[i] = (float)src[i] * scale;
    }
}

void nx_scalar_f32_to_f16_bulk(const float *src, uint16_t *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        dst[i] = nx_fp32_to_fp16(src[i]);
    }
}

float nx_scalar_quantize_i8(const float *src, int8_t *dst, size_t n) {
    float max = 0.0f;
    for (size_t i = 0; i < n; i++) {
        const float a = fabsf(src[i]);
        if (a > max) {
            max = a;
        }
    }
    const float scale = (max > 1e-8f) ? (max / 127.0f) : 1.0f;
    const float inv = (scale > 1e-8f) ? (1.0f / scale) : 0.0f;
    for (size_t i = 0; i < n; i++) {
        float v = roundf(src[i] * inv);
        if (v < -127.0f) {
            v = -127.0f;
        }
        if (v > 127.0f) {
            v = 127.0f;
        }
        dst[i] = (int8_t)v;
    }
    return scale;
}

float nx_scalar_quantize_i16(const float *src, int16_t *dst, size_t n) {
    float max = 0.0f;
    for (size_t i = 0; i < n; i++) {
        const float a = fabsf(src[i]);
        if (a > max) {
            max = a;
        }
    }
    const float scale = (max > 1e-8f) ? (max / 32767.0f) : 1.0f;
    const float inv = (scale > 1e-8f) ? (1.0f / scale) : 0.0f;
    for (size_t i = 0; i < n; i++) {
        float v = roundf(src[i] * inv);
        if (v < -32767.0f) {
            v = -32767.0f;
        }
        if (v > 32767.0f) {
            v = 32767.0f;
        }
        dst[i] = (int16_t)v;
    }
    return scale;
}

void nx_scalar_softmax(float *x, size_t n) {
    if (n == 0) {
        return;
    }
    float maxv = -INFINITY;
    for (size_t i = 0; i < n; i++) {
        if (x[i] > maxv) {
            maxv = x[i];
        }
    }
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        const float e = expf(x[i] - maxv);
        x[i] = e;
        sum += e;
    }
    if (sum <= 0.0f) {
        return;
    }
    const float inv = 1.0f / sum;
    for (size_t i = 0; i < n; i++) {
        x[i] *= inv;
    }
}

void nx_scalar_swiglu(float *gate, const float *up, size_t n) {
    for (size_t i = 0; i < n; i++) {
        const float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

void nx_scalar_silu(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) {
        const float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}

void nx_scalar_rope_apply(float *vec, size_t head_dim, const float *cos_tab,
                          const float *sin_tab) {
    const size_t half = head_dim / 2;
    for (size_t i = 0; i < half; i++) {
        const float a = vec[i];
        const float b = vec[i + half];
        const float c = cos_tab[i];
        const float s = sin_tab[i];
        vec[i] = a * c - b * s;
        vec[i + half] = b * c + a * s;
    }
}

void nx_pack_pairs_i16(const int16_t *xq, size_t n_tokens, size_t cols, int16_t *xp) {
    const size_t pairs = n_tokens / 2;
    for (size_t b = 0; b < pairs; b++) {
        const int16_t *a = xq + 2 * b * cols;
        const int16_t *c = xq + (2 * b + 1) * cols;
        int16_t *dst = xp + b * cols * 2;
        size_t off = 0;
        while (off + 32 <= cols) {
            int16_t *d = dst + off * 2;
            memcpy(d, a + off, 8 * sizeof(int16_t));
            memcpy(d + 8, c + off, 8 * sizeof(int16_t));
            memcpy(d + 16, a + off + 8, 8 * sizeof(int16_t));
            memcpy(d + 24, c + off + 8, 8 * sizeof(int16_t));
            memcpy(d + 32, a + off + 16, 8 * sizeof(int16_t));
            memcpy(d + 40, c + off + 16, 8 * sizeof(int16_t));
            memcpy(d + 48, a + off + 24, 8 * sizeof(int16_t));
            memcpy(d + 56, c + off + 24, 8 * sizeof(int16_t));
            off += 32;
        }
        while (off < cols) {
            dst[off * 2] = a[off];
            dst[off * 2 + 1] = c[off];
            off += 1;
        }
    }
}

void nx_rope_inv_freq(float *inv_freq, size_t head_dim, float theta) {
    const size_t half = head_dim / 2;
    for (size_t i = 0; i < half; i++) {
        const float exponent = (float)(2 * i) / (float)head_dim;
        inv_freq[i] = powf(theta, -exponent);
    }
}

void nx_rope_precompute(float *cos_out, float *sin_out, size_t head_dim, size_t position,
                        float theta) {
    const size_t half = head_dim / 2;
    for (size_t i = 0; i < half; i++) {
        const float exponent = (float)(2 * i) / (float)head_dim;
        const float inv = powf(theta, -exponent);
        const float angle = (float)position * inv;
        cos_out[i] = cosf(angle);
        sin_out[i] = sinf(angle);
    }
}

void nx_rope_precompute_cached(float *cos_out, float *sin_out, const float *inv_freq, size_t n,
                               size_t position) {
    const float pos = (float)position;
    for (size_t i = 0; i < n; i++) {
        const float angle = pos * inv_freq[i];
        cos_out[i] = cosf(angle);
        sin_out[i] = sinf(angle);
    }
}
