#include "nx_internal.h"

#include <arm_neon.h>
#include <math.h>

void nx_scalar_wht_f32(float *x, size_t n);

static inline float nx_hsum4(float32x4_t v) {
    const float32x2_t s = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    return vget_lane_f32(s, 0) + vget_lane_f32(s, 1);
}

static inline float nx_hmax4(float32x4_t v) {
    const float32x2_t s = vmax_f32(vget_low_f32(v), vget_high_f32(v));
    const float a = vget_lane_f32(s, 0);
    const float b = vget_lane_f32(s, 1);
    return a > b ? a : b;
}

static inline float32x4_t nx_load_f16x4(const uint16_t *p) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
}

static inline float32x4_t nx_load_bf16x4(const uint16_t *p) {
    const uint32x4_t v = vmovl_u16(vld1_u16(p));
    return vreinterpretq_f32_u32(vshlq_n_u32(v, 16));
}

static inline void nx_store_f16x4(uint16_t *p, float32x4_t v) {
    vst1_u16(p, vreinterpret_u16_f16(vcvt_f16_f32(v)));
}

static inline float32x4_t nx_neon_exp_ps(float32x4_t x) {
    const float32x4_t exp_hi = vdupq_n_f32(88.3762626647949f);
    const float32x4_t exp_lo = vdupq_n_f32(-88.3762626647949f);
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634074f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    x = vminq_f32(vmaxq_f32(x, exp_lo), exp_hi);
    float32x4_t n = vrndmq_f32(vfmaq_f32(vdupq_n_f32(0.5f), x, log2e));
    float32x4_t r = vfmsq_f32(x, n, ln2_hi);
    r = vfmsq_f32(r, n, ln2_lo);
    const float32x4_t z = vmulq_f32(r, r);
    float32x4_t p = vdupq_n_f32(1.98756915e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(r, p, z);
    p = vaddq_f32(p, vdupq_n_f32(1.0f));
    const int32x4_t e = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(0x7f));
    const float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(e, 23));
    return vmulq_f32(p, pow2n);
}

static inline float32x4_t nx_neon_sigmoid_ps(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t two = vdupq_n_f32(2.0f);
    const float32x4_t z = vaddq_f32(one, nx_neon_exp_ps(vnegq_f32(x)));
    float32x4_t r = vrecpeq_f32(z);
    r = vmulq_f32(r, vfmsq_f32(two, z, r));
    r = vmulq_f32(r, vfmsq_f32(two, z, r));
    r = vmulq_f32(r, vfmsq_f32(two, z, r));
    return r;
}

float nx_neon_dot_f32(const float *a, const float *b, size_t n) {
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    size_t i = 0;
    while (i + 16 <= n) {
        a0 = vfmaq_f32(a0, vld1q_f32(a + i), vld1q_f32(b + i));
        a1 = vfmaq_f32(a1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        a2 = vfmaq_f32(a2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        a3 = vfmaq_f32(a3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
        i += 16;
    }
    while (i + 4 <= n) {
        a0 = vfmaq_f32(a0, vld1q_f32(a + i), vld1q_f32(b + i));
        i += 4;
    }
    float acc = nx_hsum4(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    while (i < n) {
        acc += a[i] * b[i];
        i += 1;
    }
    return acc;
}

float nx_neon_dot_f16(const uint16_t *src, const float *x, size_t n) {
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    while (i + 8 <= n) {
        a0 = vfmaq_f32(a0, nx_load_f16x4(src + i), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, nx_load_f16x4(src + i + 4), vld1q_f32(x + i + 4));
        i += 8;
    }
    while (i + 4 <= n) {
        a0 = vfmaq_f32(a0, nx_load_f16x4(src + i), vld1q_f32(x + i));
        i += 4;
    }
    float acc = nx_hsum4(vaddq_f32(a0, a1));
    while (i < n) {
        acc += nx_fp16_to_fp32(src[i]) * x[i];
        i += 1;
    }
    return acc;
}

float nx_neon_dot_f16_self(const uint16_t *src, size_t n) {
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    while (i + 8 <= n) {
        const float32x4_t v0 = nx_load_f16x4(src + i);
        const float32x4_t v1 = nx_load_f16x4(src + i + 4);
        a0 = vfmaq_f32(a0, v0, v0);
        a1 = vfmaq_f32(a1, v1, v1);
        i += 8;
    }
    while (i + 4 <= n) {
        const float32x4_t v0 = nx_load_f16x4(src + i);
        a0 = vfmaq_f32(a0, v0, v0);
        i += 4;
    }
    float acc = nx_hsum4(vaddq_f32(a0, a1));
    while (i < n) {
        const float v = nx_fp16_to_fp32(src[i]);
        acc += v * v;
        i += 1;
    }
    return acc;
}

float nx_neon_dot_bf16(const uint16_t *src, const float *x, size_t n) {
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    while (i + 8 <= n) {
        a0 = vfmaq_f32(a0, nx_load_bf16x4(src + i), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, nx_load_bf16x4(src + i + 4), vld1q_f32(x + i + 4));
        i += 8;
    }
    while (i + 4 <= n) {
        a0 = vfmaq_f32(a0, nx_load_bf16x4(src + i), vld1q_f32(x + i));
        i += 4;
    }
    float acc = nx_hsum4(vaddq_f32(a0, a1));
    while (i < n) {
        acc += nx_bf16_to_fp32(src[i]) * x[i];
        i += 1;
    }
    return acc;
}

void nx_neon_dot_f16_group(const uint16_t *k, const float *q, size_t dim, float *sc, int g) {
    for (int h = 0; h < g; h++) {
        sc[h] = nx_neon_dot_f16(k, q + (size_t)h * dim, dim);
    }
}

void nx_neon_axpy_f16_group(const uint16_t *v, const float *sc, float *out, size_t dim, int g) {
    for (int h = 0; h < g; h++) {
        float *o = out + (size_t)h * dim;
        const float32x4_t w = vdupq_n_f32(sc[h]);
        size_t i = 0;
        while (i + 8 <= dim) {
            vst1q_f32(o + i, vfmaq_f32(vld1q_f32(o + i), w, nx_load_f16x4(v + i)));
            vst1q_f32(o + i + 4, vfmaq_f32(vld1q_f32(o + i + 4), w, nx_load_f16x4(v + i + 4)));
            i += 8;
        }
        while (i + 4 <= dim) {
            vst1q_f32(o + i, vfmaq_f32(vld1q_f32(o + i), w, nx_load_f16x4(v + i)));
            i += 4;
        }
        while (i < dim) {
            o[i] += sc[h] * nx_fp16_to_fp32(v[i]);
            i += 1;
        }
    }
}

void nx_neon_dot_f32_group(const float *k, const float *q, size_t dim, float *sc, int g) {
    for (int h = 0; h < g; h++) {
        sc[h] = nx_neon_dot_f32(k, q + (size_t)h * dim, dim);
    }
}

void nx_neon_axpy_f32_group(const float *v, const float *sc, float *out, size_t dim, int g) {
    for (int h = 0; h < g; h++) {
        float *o = out + (size_t)h * dim;
        const float32x4_t w = vdupq_n_f32(sc[h]);
        size_t i = 0;
        while (i + 8 <= dim) {
            vst1q_f32(o + i, vfmaq_f32(vld1q_f32(o + i), w, vld1q_f32(v + i)));
            vst1q_f32(o + i + 4, vfmaq_f32(vld1q_f32(o + i + 4), w, vld1q_f32(v + i + 4)));
            i += 8;
        }
        while (i + 4 <= dim) {
            vst1q_f32(o + i, vfmaq_f32(vld1q_f32(o + i), w, vld1q_f32(v + i)));
            i += 4;
        }
        while (i < dim) {
            o[i] += sc[h] * v[i];
            i += 1;
        }
    }
}

static inline float32x4_t nx_load_i8x4_f32(const int8_t *p) {
    return vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(vld1_s8(p)))));
}

void nx_neon_dot_i8_group(const int8_t *k, float k_scale, const float *q, size_t dim, float *sc,
                          int g) {
    for (int h = 0; h < g; h++) {
        const float *qh = q + (size_t)h * dim;
        float32x4_t acc = vdupq_n_f32(0.0f);
        size_t i = 0;
        while (i + 16 <= dim) {
            acc = vfmaq_f32(acc, nx_load_i8x4_f32(k + i), vld1q_f32(qh + i));
            acc = vfmaq_f32(acc, nx_load_i8x4_f32(k + i + 4), vld1q_f32(qh + i + 4));
            acc = vfmaq_f32(acc, nx_load_i8x4_f32(k + i + 8), vld1q_f32(qh + i + 8));
            acc = vfmaq_f32(acc, nx_load_i8x4_f32(k + i + 12), vld1q_f32(qh + i + 12));
            i += 16;
        }
        while (i + 4 <= dim) {
            acc = vfmaq_f32(acc, nx_load_i8x4_f32(k + i), vld1q_f32(qh + i));
            i += 4;
        }
        float a = nx_hsum4(acc);
        while (i < dim) {
            a += (float)k[i] * qh[i];
            i += 1;
        }
        sc[h] = a * k_scale;
    }
}

void nx_neon_axpy_i8_group(const int8_t *v, float v_scale, const float *sc, float *out,
                           size_t dim, int g) {
    for (int h = 0; h < g; h++) {
        float *o = out + (size_t)h * dim;
        const float32x4_t w = vdupq_n_f32(sc[h] * v_scale);
        size_t i = 0;
        while (i + 16 <= dim) {
            vst1q_f32(o + i, vfmaq_f32(vld1q_f32(o + i), w, nx_load_i8x4_f32(v + i)));
            vst1q_f32(o + i + 4, vfmaq_f32(vld1q_f32(o + i + 4), w, nx_load_i8x4_f32(v + i + 4)));
            vst1q_f32(o + i + 8, vfmaq_f32(vld1q_f32(o + i + 8), w, nx_load_i8x4_f32(v + i + 8)));
            vst1q_f32(o + i + 12, vfmaq_f32(vld1q_f32(o + i + 12), w, nx_load_i8x4_f32(v + i + 12)));
            i += 16;
        }
        while (i + 4 <= dim) {
            vst1q_f32(o + i, vfmaq_f32(vld1q_f32(o + i), w, nx_load_i8x4_f32(v + i)));
            i += 4;
        }
        while (i < dim) {
            o[i] += sc[h] * v_scale * (float)v[i];
            i += 1;
        }
    }
}

void nx_neon_axpy_f16_group_block(const uint16_t *v_base, size_t v_stride, const float *scores,
                                  size_t score_stride, size_t n_keys, float *out, size_t dim,
                                  int g) {
    float wbuf[8];
    for (size_t k = 0; k < n_keys; k++) {
        for (int h = 0; h < g && h < 8; h++) {
            wbuf[h] = scores[(size_t)h * score_stride + k];
        }
        nx_neon_axpy_f16_group(v_base + k * v_stride, wbuf, out, dim, g);
    }
}

void nx_neon_axpy_i8_group_block(const int8_t *v_base, size_t v_stride, const float *v_scales,
                                 size_t v_scale_stride, const float *scores, size_t score_stride,
                                 size_t n_keys, float *out, size_t dim, int g) {
    float wbuf[8];
    for (size_t k = 0; k < n_keys; k++) {
        const float vs = v_scales[k * v_scale_stride];
        for (int h = 0; h < g && h < 8; h++) {
            wbuf[h] = scores[(size_t)h * score_stride + k] * vs;
        }
        nx_neon_axpy_i8_group(v_base + k * v_stride, 1.0f, wbuf, out, dim, g);
    }
}

void nx_neon_axpy_f32_group_block(const float *v_base, size_t v_stride, const float *scores,
                                  size_t score_stride, size_t n_keys, float *out, size_t dim,
                                  int g) {
    float wbuf[8];
    for (size_t k = 0; k < n_keys; k++) {
        for (int h = 0; h < g && h < 8; h++) {
            wbuf[h] = scores[(size_t)h * score_stride + k];
        }
        nx_neon_axpy_f32_group(v_base + k * v_stride, wbuf, out, dim, g);
    }
}

void nx_neon_wht_f32(float *x, size_t n) {
    nx_scalar_wht_f32(x, n);
}

void nx_neon_moe_combine4_f32(float *dst, const float *s0, float w0, const float *s1, float w1,
                              const float *s2, float w2, const float *s3, float w3, size_t n) {
    const float32x4_t vw0 = vdupq_n_f32(w0);
    const float32x4_t vw1 = vdupq_n_f32(w1);
    const float32x4_t vw2 = vdupq_n_f32(w2);
    const float32x4_t vw3 = vdupq_n_f32(w3);
    size_t i = 0;
    while (i + 4 <= n) {
        float32x4_t acc = vmulq_f32(vw0, vld1q_f32(s0 + i));
        acc = vfmaq_f32(acc, vw1, vld1q_f32(s1 + i));
        acc = vfmaq_f32(acc, vw2, vld1q_f32(s2 + i));
        acc = vfmaq_f32(acc, vw3, vld1q_f32(s3 + i));
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), acc));
        i += 4;
    }
    while (i < n) {
        dst[i] += w0 * s0[i] + w1 * s1[i] + w2 * s2[i] + w3 * s3[i];
        i += 1;
    }
}

size_t nx_neon_argmax_f32(const float *x, size_t n) {
    if (n == 0) {
        return 0;
    }
    if (n < 4) {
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
    static const int32_t kOff[4] = {0, 1, 2, 3};
    const int32x4_t off = vld1q_s32(kOff);
    float32x4_t bestv = vld1q_f32(x);
    int32x4_t besti = vaddq_s32(vdupq_n_s32(0), off);
    size_t i = 4;
    while (i + 4 <= n) {
        const float32x4_t v = vld1q_f32(x + i);
        const uint32x4_t mask = vcgtq_f32(v, bestv);
        bestv = vbslq_f32(mask, v, bestv);
        besti = vbslq_s32(mask, vaddq_s32(vdupq_n_s32((int32_t)i), off), besti);
        i += 4;
    }
    float lanev[4];
    int32_t lanel[4];
    vst1q_f32(lanev, bestv);
    vst1q_s32(lanel, besti);
    size_t best = (size_t)lanel[0];
    float bv = lanev[0];
    for (int lane = 1; lane < 4; lane++) {
        const float v = lanev[lane];
        const size_t idx = (size_t)lanel[lane];
        if (v > bv || (v == bv && idx < best)) {
            bv = v;
            best = idx;
        }
    }
    while (i < n) {
        if (x[i] > bv) {
            bv = x[i];
            best = i;
        }
        i += 1;
    }
    return best;
}

void nx_neon_axpy_f32(float *dst, const float *src, float w, size_t n) {
    const float32x4_t vw = vdupq_n_f32(w);
    size_t i = 0;
    while (i + 8 <= n) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vw, vld1q_f32(src + i)));
        vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), vw, vld1q_f32(src + i + 4)));
        i += 8;
    }
    while (i + 4 <= n) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vw, vld1q_f32(src + i)));
        i += 4;
    }
    while (i < n) {
        dst[i] += w * src[i];
        i += 1;
    }
}

void nx_neon_axpy_f16(float *dst, const uint16_t *src, float w, size_t n) {
    const float32x4_t vw = vdupq_n_f32(w);
    size_t i = 0;
    while (i + 8 <= n) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vw, nx_load_f16x4(src + i)));
        vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), vw, nx_load_f16x4(src + i + 4)));
        i += 8;
    }
    while (i + 4 <= n) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vw, nx_load_f16x4(src + i)));
        i += 4;
    }
    while (i < n) {
        dst[i] += w * nx_fp16_to_fp32(src[i]);
        i += 1;
    }
}

void nx_neon_vec_add(float *dst, const float *src, size_t n) {
    size_t i = 0;
    while (i + 8 <= n) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
        i += 8;
    }
    while (i + 4 <= n) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        i += 4;
    }
    while (i < n) {
        dst[i] += src[i];
        i += 1;
    }
}

void nx_neon_vec_scale(float *dst, float scale, size_t n) {
    const float32x4_t vs = vdupq_n_f32(scale);
    size_t i = 0;
    while (i + 8 <= n) {
        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vs));
        vst1q_f32(dst + i + 4, vmulq_f32(vld1q_f32(dst + i + 4), vs));
        i += 8;
    }
    while (i + 4 <= n) {
        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vs));
        i += 4;
    }
    while (i < n) {
        dst[i] *= scale;
        i += 1;
    }
}

void nx_neon_rmsnorm_apply(float *out, const float *x, const float *weight, float scale,
                           size_t n) {
    const float32x4_t vs = vdupq_n_f32(scale);
    size_t i = 0;
    while (i + 8 <= n) {
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vs), vld1q_f32(weight + i)));
        vst1q_f32(out + i + 4,
                  vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vs), vld1q_f32(weight + i + 4)));
        i += 8;
    }
    while (i + 4 <= n) {
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vs), vld1q_f32(weight + i)));
        i += 4;
    }
    while (i < n) {
        out[i] = x[i] * scale * weight[i];
        i += 1;
    }
}

void nx_neon_convert_f16(const uint16_t *src, float *dst, size_t n) {
    size_t i = 0;
    while (i + 8 <= n) {
        vst1q_f32(dst + i, nx_load_f16x4(src + i));
        vst1q_f32(dst + i + 4, nx_load_f16x4(src + i + 4));
        i += 8;
    }
    while (i + 4 <= n) {
        vst1q_f32(dst + i, nx_load_f16x4(src + i));
        i += 4;
    }
    while (i < n) {
        dst[i] = nx_fp16_to_fp32(src[i]);
        i += 1;
    }
}

void nx_neon_convert_bf16(const uint16_t *src, float *dst, size_t n) {
    size_t i = 0;
    while (i + 8 <= n) {
        vst1q_f32(dst + i, nx_load_bf16x4(src + i));
        vst1q_f32(dst + i + 4, nx_load_bf16x4(src + i + 4));
        i += 8;
    }
    while (i + 4 <= n) {
        vst1q_f32(dst + i, nx_load_bf16x4(src + i));
        i += 4;
    }
    while (i < n) {
        dst[i] = nx_bf16_to_fp32(src[i]);
        i += 1;
    }
}

static inline float32x4_t nx_load_i8x8_lo_f32(const int8_t *p) {
    return vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(vld1_s8(p)))));
}

void nx_neon_convert_i8_scaled(const int8_t *src, float scale, float *dst, size_t n) {
    const float32x4_t vs = vdupq_n_f32(scale);
    size_t i = 0;
    while (i + 8 <= n) {
        const int16x8_t w = vmovl_s8(vld1_s8(src + i));
        vst1q_f32(dst + i, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w))), vs));
        vst1q_f32(dst + i + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w))), vs));
        i += 8;
    }
    while (i + 4 <= n) {
        vst1q_f32(dst + i, vmulq_f32(nx_load_i8x8_lo_f32(src + i), vs));
        i += 4;
    }
    while (i < n) {
        dst[i] = (float)src[i] * scale;
        i += 1;
    }
}

void nx_neon_f32_to_f16_bulk(const float *src, uint16_t *dst, size_t n) {
    size_t i = 0;
    while (i + 8 <= n) {
        nx_store_f16x4(dst + i, vld1q_f32(src + i));
        nx_store_f16x4(dst + i + 4, vld1q_f32(src + i + 4));
        i += 8;
    }
    while (i + 4 <= n) {
        nx_store_f16x4(dst + i, vld1q_f32(src + i));
        i += 4;
    }
    while (i < n) {
        dst[i] = nx_fp32_to_fp16(src[i]);
        i += 1;
    }
}

static float nx_neon_max_abs(const float *src, size_t n) {
    float32x4_t vmax = vdupq_n_f32(0.0f);
    size_t i = 0;
    while (i + 4 <= n) {
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + i)));
        i += 4;
    }
    float max = nx_hmax4(vmax);
    while (i < n) {
        const float a = fabsf(src[i]);
        if (a > max) {
            max = a;
        }
        i += 1;
    }
    return max;
}

float nx_neon_quantize_i8(const float *src, int8_t *dst, size_t n) {
    const float max = nx_neon_max_abs(src, n);
    const float scale = (max > 1e-8f) ? (max / 127.0f) : 1.0f;
    const float inv = (scale > 1e-8f) ? (1.0f / scale) : 0.0f;
    const float32x4_t vinv = vdupq_n_f32(inv);
    const int32x4_t lo = vdupq_n_s32(-127);
    const int32x4_t hi = vdupq_n_s32(127);
    size_t i = 0;
    while (i + 4 <= n) {
        int32x4_t v = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i), vinv));
        v = vminq_s32(vmaxq_s32(v, lo), hi);
        const int16x4_t narrow = vqmovn_s32(v);
        const int8x8_t packed = vqmovn_s16(vcombine_s16(narrow, vdup_n_s16(0)));
        vst1_lane_s8(dst + i, packed, 0);
        vst1_lane_s8(dst + i + 1, packed, 1);
        vst1_lane_s8(dst + i + 2, packed, 2);
        vst1_lane_s8(dst + i + 3, packed, 3);
        i += 4;
    }
    while (i < n) {
        float v = roundf(src[i] * inv);
        if (v < -127.0f) {
            v = -127.0f;
        }
        if (v > 127.0f) {
            v = 127.0f;
        }
        dst[i] = (int8_t)v;
        i += 1;
    }
    return scale;
}

float nx_neon_quantize_i16(const float *src, int16_t *dst, size_t n) {
    const float max = nx_neon_max_abs(src, n);
    const float scale = (max > 1e-8f) ? (max / 32767.0f) : 1.0f;
    const float inv = (scale > 1e-8f) ? (1.0f / scale) : 0.0f;
    const float32x4_t vinv = vdupq_n_f32(inv);
    const int32x4_t lo = vdupq_n_s32(-32767);
    const int32x4_t hi = vdupq_n_s32(32767);
    size_t i = 0;
    while (i + 4 <= n) {
        int32x4_t v = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i), vinv));
        v = vminq_s32(vmaxq_s32(v, lo), hi);
        vst1_s16(dst + i, vqmovn_s32(v));
        i += 4;
    }
    while (i < n) {
        float v = roundf(src[i] * inv);
        if (v < -32767.0f) {
            v = -32767.0f;
        }
        if (v > 32767.0f) {
            v = 32767.0f;
        }
        dst[i] = (int16_t)v;
        i += 1;
    }
    return scale;
}

void nx_neon_softmax(float *x, size_t n) {
    if (n == 0) {
        return;
    }
    float32x4_t vmax = vdupq_n_f32(-INFINITY);
    size_t i = 0;
    while (i + 4 <= n) {
        vmax = vmaxq_f32(vmax, vld1q_f32(x + i));
        i += 4;
    }
    float maxv = nx_hmax4(vmax);
    while (i < n) {
        if (x[i] > maxv) {
            maxv = x[i];
        }
        i += 1;
    }
    const float32x4_t mv = vdupq_n_f32(maxv);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    i = 0;
    while (i + 4 <= n) {
        const float32x4_t e = nx_neon_exp_ps(vsubq_f32(vld1q_f32(x + i), mv));
        vst1q_f32(x + i, e);
        vsum = vaddq_f32(vsum, e);
        i += 4;
    }
    float sum = nx_hsum4(vsum);
    while (i < n) {
        const float e = expf(x[i] - maxv);
        x[i] = e;
        sum += e;
        i += 1;
    }
    if (sum <= 0.0f) {
        return;
    }
    const float32x4_t inv = vdupq_n_f32(1.0f / sum);
    const float invs = 1.0f / sum;
    i = 0;
    while (i + 4 <= n) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), inv));
        i += 4;
    }
    while (i < n) {
        x[i] *= invs;
        i += 1;
    }
}

void nx_neon_swiglu(float *gate, const float *up, size_t n) {
    size_t i = 0;
    while (i + 8 <= n) {
        const float32x4_t g0 = vld1q_f32(gate + i);
        const float32x4_t g1 = vld1q_f32(gate + i + 4);
        vst1q_f32(gate + i, vmulq_f32(vmulq_f32(g0, nx_neon_sigmoid_ps(g0)), vld1q_f32(up + i)));
        vst1q_f32(gate + i + 4,
                  vmulq_f32(vmulq_f32(g1, nx_neon_sigmoid_ps(g1)), vld1q_f32(up + i + 4)));
        i += 8;
    }
    while (i + 4 <= n) {
        const float32x4_t g = vld1q_f32(gate + i);
        vst1q_f32(gate + i, vmulq_f32(vmulq_f32(g, nx_neon_sigmoid_ps(g)), vld1q_f32(up + i)));
        i += 4;
    }
    while (i < n) {
        const float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
        i += 1;
    }
}

void nx_neon_silu(float *x, size_t n) {
    size_t i = 0;
    while (i + 4 <= n) {
        const float32x4_t v = vld1q_f32(x + i);
        vst1q_f32(x + i, vmulq_f32(v, nx_neon_sigmoid_ps(v)));
        i += 4;
    }
    while (i < n) {
        const float v = x[i];
        x[i] = v / (1.0f + expf(-v));
        i += 1;
    }
}

void nx_neon_rope_apply(float *vec, size_t head_dim, const float *cos_tab, const float *sin_tab) {
    const size_t half = head_dim / 2;
    size_t i = 0;
    while (i + 4 <= half) {
        const float32x4_t a = vld1q_f32(vec + i);
        const float32x4_t b = vld1q_f32(vec + i + half);
        const float32x4_t c = vld1q_f32(cos_tab + i);
        const float32x4_t s = vld1q_f32(sin_tab + i);
        vst1q_f32(vec + i, vfmsq_f32(vmulq_f32(a, c), b, s));
        vst1q_f32(vec + i + half, vfmaq_f32(vmulq_f32(b, c), a, s));
        i += 4;
    }
    while (i < half) {
        const float a = vec[i];
        const float b = vec[i + half];
        const float c = cos_tab[i];
        const float s = sin_tab[i];
        vec[i] = a * c - b * s;
        vec[i + half] = b * c + a * s;
        i += 1;
    }
}
