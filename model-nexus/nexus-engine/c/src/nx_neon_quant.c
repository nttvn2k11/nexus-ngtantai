#include "nx_internal.h"

#include <arm_neon.h>
#include <string.h>

float nx_neon_dot_f32(const float *a, const float *b, size_t n);
void nx_neon_convert_f16(const uint16_t *src, float *dst, size_t n);
void nx_neon_convert_bf16(const uint16_t *src, float *dst, size_t n);

static inline uint16_t nx_ld_u16n(const void *p) {
    uint16_t v;
    memcpy(&v, p, sizeof v);
    return v;
}

static inline float nx_ld_f16n(const void *p) {
    return nx_fp16_to_fp32(nx_ld_u16n(p));
}

static inline void nx_scale_min_k4n(size_t j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)(((q[j + 4] >> 4) & 0x0F) | ((q[j] >> 6) << 4));
    }
}

static inline float nx_hsum4n(float32x4_t v) {
    const float32x2_t s = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    return vget_lane_f32(s, 0) + vget_lane_f32(s, 1);
}

static inline void nx_unpack16(const uint8_t *qs, int hi_nib, float32x4_t out[4]) {
    const uint8x16_t q = vld1q_u8(qs);
    const uint8x16_t n = hi_nib ? vshrq_n_u8(q, 4) : vandq_u8(q, vdupq_n_u8(0x0F));
    const uint8x8_t lo = vget_low_u8(n);
    const uint8x8_t hi = vget_high_u8(n);
    out[0] = vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(lo))));
    out[1] = vcvtq_f32_u32(vmovl_u16(vget_high_u16(vmovl_u8(lo))));
    out[2] = vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(hi))));
    out[3] = vcvtq_f32_u32(vmovl_u16(vget_high_u16(vmovl_u8(hi))));
}

static inline float32x4_t nx_i8x4_to_f32(const int8_t *p) {
    return vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(vld1_s8(p)))));
}

static float nx_dot_q4_0_neon(const uint8_t *p, const float *x, size_t n) {
    float sum = 0.0f;
    size_t off = 0;
    while (off + 32 <= n) {
        const float d = nx_ld_f16n(p);
        float32x4_t sw0 = vdupq_n_f32(0.0f);
        float32x4_t sw1 = vdupq_n_f32(0.0f);
        float32x4_t sw2 = vdupq_n_f32(0.0f);
        float32x4_t sw3 = vdupq_n_f32(0.0f);
        float32x4_t sx0 = vdupq_n_f32(0.0f);
        float32x4_t sx1 = vdupq_n_f32(0.0f);
        float32x4_t w[4];
        nx_unpack16(p + 2, 0, w);
        const float32x4_t x0 = vld1q_f32(x + off);
        const float32x4_t x1 = vld1q_f32(x + off + 4);
        const float32x4_t x2 = vld1q_f32(x + off + 8);
        const float32x4_t x3 = vld1q_f32(x + off + 12);
        sw0 = vfmaq_f32(sw0, w[0], x0);
        sw1 = vfmaq_f32(sw1, w[1], x1);
        sw2 = vfmaq_f32(sw2, w[2], x2);
        sw3 = vfmaq_f32(sw3, w[3], x3);
        sx0 = vaddq_f32(sx0, vaddq_f32(x0, x1));
        sx1 = vaddq_f32(sx1, vaddq_f32(x2, x3));
        nx_unpack16(p + 2, 1, w);
        const float32x4_t x4 = vld1q_f32(x + off + 16);
        const float32x4_t x5 = vld1q_f32(x + off + 20);
        const float32x4_t x6 = vld1q_f32(x + off + 24);
        const float32x4_t x7 = vld1q_f32(x + off + 28);
        sw0 = vfmaq_f32(sw0, w[0], x4);
        sw1 = vfmaq_f32(sw1, w[1], x5);
        sw2 = vfmaq_f32(sw2, w[2], x6);
        sw3 = vfmaq_f32(sw3, w[3], x7);
        sx0 = vaddq_f32(sx0, vaddq_f32(x4, x5));
        sx1 = vaddq_f32(sx1, vaddq_f32(x6, x7));
        const float32x4_t sw = vaddq_f32(vaddq_f32(sw0, sw1), vaddq_f32(sw2, sw3));
        const float32x4_t sx = vaddq_f32(sx0, sx1);
        sum += d * (nx_hsum4n(sw) - 8.0f * nx_hsum4n(sx));
        off += 32;
        p += sizeof(nx_block_q4_0);
    }
    if (off < n) {
        float tmp[NX_QK4_0];
        const int got = nx_dequant_block(NX_TYPE_Q4_0, p, tmp);
        if (got > 0) {
            sum += nx_neon_dot_f32(tmp, x + off, (size_t)got);
        }
    }
    return sum;
}

static float nx_dot_q8_0_neon(const uint8_t *p, const float *x, size_t n) {
    float sum = 0.0f;
    size_t off = 0;
    while (off + 32 <= n) {
        const float d = nx_ld_f16n(p);
        const int8_t *qs = (const int8_t *)(p + 2);
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f);
        float32x4_t acc3 = vdupq_n_f32(0.0f);
        acc0 = vfmaq_f32(acc0, nx_i8x4_to_f32(qs + 0), vld1q_f32(x + off + 0));
        acc1 = vfmaq_f32(acc1, nx_i8x4_to_f32(qs + 4), vld1q_f32(x + off + 4));
        acc2 = vfmaq_f32(acc2, nx_i8x4_to_f32(qs + 8), vld1q_f32(x + off + 8));
        acc3 = vfmaq_f32(acc3, nx_i8x4_to_f32(qs + 12), vld1q_f32(x + off + 12));
        acc0 = vfmaq_f32(acc0, nx_i8x4_to_f32(qs + 16), vld1q_f32(x + off + 16));
        acc1 = vfmaq_f32(acc1, nx_i8x4_to_f32(qs + 20), vld1q_f32(x + off + 20));
        acc2 = vfmaq_f32(acc2, nx_i8x4_to_f32(qs + 24), vld1q_f32(x + off + 24));
        acc3 = vfmaq_f32(acc3, nx_i8x4_to_f32(qs + 28), vld1q_f32(x + off + 28));
        sum += d * nx_hsum4n(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
        off += 32;
        p += sizeof(nx_block_q8_0);
    }
    if (off < n) {
        float tmp[NX_QK4_0];
        const int got = nx_dequant_block(NX_TYPE_Q8_0, p, tmp);
        if (got > 0) {
            sum += nx_neon_dot_f32(tmp, x + off, (size_t)got);
        }
    }
    return sum;
}

static float nx_dot_q4_k_neon(const uint8_t *p, const float *x, size_t n) {
    float sum = 0.0f;
    size_t off = 0;
    while (off + NX_QK_K <= n) {
        const float d = nx_ld_f16n(p);
        const float dmin = nx_ld_f16n(p + 2);
        const uint8_t *scales = p + 4;
        const uint8_t *qs = p + 16;
        for (size_t j = 0; j < 8; j++) {
            uint8_t sc, mm;
            nx_scale_min_k4n(j, scales, &sc, &mm);
            const float dl = d * (float)sc;
            const float ml = dmin * (float)mm;
            const int hi_nib = (j & 1) != 0;
            const uint8_t *qptr = qs + 32 * (j / 2);
            const float *xp = x + off + j * 32;
            float32x4_t sw0 = vdupq_n_f32(0.0f);
            float32x4_t sw1 = vdupq_n_f32(0.0f);
            float32x4_t sw2 = vdupq_n_f32(0.0f);
            float32x4_t sw3 = vdupq_n_f32(0.0f);
            float32x4_t sx0 = vdupq_n_f32(0.0f);
            float32x4_t sx1 = vdupq_n_f32(0.0f);
            float32x4_t w[4];
            for (int half = 0; half < 2; half++) {
                nx_unpack16(qptr + half * 16, hi_nib, w);
                const float *xh = xp + half * 16;
                const float32x4_t x0 = vld1q_f32(xh + 0);
                const float32x4_t x1 = vld1q_f32(xh + 4);
                const float32x4_t x2 = vld1q_f32(xh + 8);
                const float32x4_t x3 = vld1q_f32(xh + 12);
                sw0 = vfmaq_f32(sw0, w[0], x0);
                sw1 = vfmaq_f32(sw1, w[1], x1);
                sw2 = vfmaq_f32(sw2, w[2], x2);
                sw3 = vfmaq_f32(sw3, w[3], x3);
                sx0 = vaddq_f32(sx0, vaddq_f32(x0, x1));
                sx1 = vaddq_f32(sx1, vaddq_f32(x2, x3));
            }
            const float32x4_t sw = vaddq_f32(vaddq_f32(sw0, sw1), vaddq_f32(sw2, sw3));
            const float32x4_t sx = vaddq_f32(sx0, sx1);
            sum += dl * nx_hsum4n(sw) - ml * nx_hsum4n(sx);
        }
        off += NX_QK_K;
        p += sizeof(nx_block_q4_K);
    }
    if (off < n) {
        float tmp[NX_QK_K];
        const int got = nx_dequant_block(NX_TYPE_Q4_K, p, tmp);
        if (got > 0) {
            sum += nx_neon_dot_f32(tmp, x + off, (size_t)got);
        }
    }
    return sum;
}

static float nx_dot_dequant_neon(int type, const uint8_t *p, const float *x, size_t n) {
    const int block = nx_type_block(type);
    const size_t bsize = nx_type_size(type);
    if (block <= 0 || bsize == 0) {
        return 0.0f;
    }
    float tmp[NX_QK_K];
    float acc = 0.0f;
    size_t off = 0;
    while (off < n) {
        const int got = nx_dequant_block(type, p, tmp);
        if (got <= 0) {
            break;
        }
        acc += nx_neon_dot_f32(tmp, x + off, (size_t)got);
        off += (size_t)got;
        p += bsize;
    }
    return acc;
}

float nx_neon_quant_row_dot(int type, const void *src, const float *x, size_t n) {
    const uint8_t *p = (const uint8_t *)src;
    switch (type) {
        case NX_TYPE_Q4_0: return nx_dot_q4_0_neon(p, x, n);
        case NX_TYPE_Q8_0: return nx_dot_q8_0_neon(p, x, n);
        case NX_TYPE_Q4_K: return nx_dot_q4_k_neon(p, x, n);
        case NX_TYPE_Q5_K: return nx_dot_dequant_neon(type, p, x, n);
        default: return 0.0f;
    }
}

void nx_neon_quant_row_dot_multi(int type, const void *src, const float *x, size_t n_tokens,
                                 size_t cols, float *y, size_t y_stride) {
    if (n_tokens == 1) {
        y[0] = nx_neon_quant_row_dot(type, src, x, cols);
        return;
    }
    const int block = nx_type_block(type);
    const size_t bsize = nx_type_size(type);
    if (block <= 0 || bsize == 0) {
        return;
    }
    for (size_t t = 0; t < n_tokens; t++) {
        y[t * y_stride] = 0.0f;
    }
    float tmp[NX_QK_K];
    const uint8_t *p = (const uint8_t *)src;
    size_t off = 0;
    while (off < cols) {
        const int got = nx_dequant_block(type, p, tmp);
        if (got <= 0) {
            break;
        }
        for (size_t t = 0; t < n_tokens; t++) {
            y[t * y_stride] += nx_neon_dot_f32(tmp, x + t * cols + off, (size_t)got);
        }
        off += (size_t)got;
        p += bsize;
    }
}

static float nx_dot_f32_i16(const float *w, const int16_t *xq, size_t n) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    while (i + 8 <= n) {
        const int16x8_t xv = vld1q_s16(xq + i);
        const float32x4_t lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(xv)));
        const float32x4_t hi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(xv)));
        acc0 = vfmaq_f32(acc0, vld1q_f32(w + i), lo);
        acc1 = vfmaq_f32(acc1, vld1q_f32(w + i + 4), hi);
        i += 8;
    }
    while (i + 4 <= n) {
        const int16x4_t xv = vld1_s16(xq + i);
        acc0 = vfmaq_f32(acc0, vld1q_f32(w + i), vcvtq_f32_s32(vmovl_s16(xv)));
        i += 4;
    }
    float a = nx_hsum4n(vaddq_f32(acc0, acc1));
    while (i < n) {
        a += w[i] * (float)xq[i];
        i += 1;
    }
    return a;
}

void nx_neon_quant_row_dot_multi_i16(int type, const void *src, const int16_t *xq,
                                     const float *sx, size_t n_tokens, size_t cols, float *y,
                                     size_t y_stride, bool accumulate) {
    const size_t bsize = nx_type_size(type);
    if (bsize == 0) {
        return;
    }
    float tmp[NX_QK_K];
    for (size_t t = 0; t < n_tokens; t++) {
        const int16_t *xrow = xq + t * cols;
        const uint8_t *p = (const uint8_t *)src;
        float acc = 0.0f;
        size_t off = 0;
        while (off < cols) {
            const int got = nx_dequant_block(type, p, tmp);
            if (got <= 0) {
                break;
            }
            acc += nx_dot_f32_i16(tmp, xrow + off, (size_t)got);
            off += (size_t)got;
            p += bsize;
        }
        float *yp = y + t * y_stride;
        *yp = accumulate ? (*yp + sx[t] * acc) : (sx[t] * acc);
    }
}

void nx_neon_quant_rows_i16(int type, const void *src, const int16_t *xq, float scale,
                            size_t n_rows, size_t cols, float *y, bool accumulate) {
    if (type != NX_TYPE_Q4_0 && type != NX_TYPE_Q8_0 && type != NX_TYPE_Q4_K &&
        type != NX_TYPE_Q5_K) {
        return;
    }
    const size_t block = (size_t)nx_type_block(type);
    const size_t row_bytes = nx_type_size(type) * (cols / block);
    const float sx = scale;
    for (size_t r = 0; r < n_rows; r++) {
        nx_neon_quant_row_dot_multi_i16(type, (const uint8_t *)src + r * row_bytes, xq, &sx, 1,
                                        cols, y + r, 1, accumulate);
    }
}

bool nx_neon_dequantize_row(int type, const void *src, float *dst, size_t n) {
    const uint8_t *p = (const uint8_t *)src;
    switch (type) {
        case NX_TYPE_F32:
            memcpy(dst, src, n * sizeof(float));
            return true;
        case NX_TYPE_F16:
            nx_neon_convert_f16((const uint16_t *)src, dst, n);
            return true;
        case NX_TYPE_BF16:
            nx_neon_convert_bf16((const uint16_t *)src, dst, n);
            return true;
        case NX_TYPE_Q4_0: {
            const float32x4_t eight = vdupq_n_f32(8.0f);
            size_t off = 0;
            while (off + 32 <= n) {
                const float32x4_t vd = vdupq_n_f32(nx_ld_f16n(p));
                float32x4_t w[4];
                nx_unpack16(p + 2, 0, w);
                for (int k = 0; k < 4; k++) {
                    vst1q_f32(dst + off + k * 4, vmulq_f32(vsubq_f32(w[k], eight), vd));
                }
                nx_unpack16(p + 2, 1, w);
                for (int k = 0; k < 4; k++) {
                    vst1q_f32(dst + off + 16 + k * 4, vmulq_f32(vsubq_f32(w[k], eight), vd));
                }
                off += 32;
                p += sizeof(nx_block_q4_0);
            }
            return off == n;
        }
        case NX_TYPE_Q8_0: {
            size_t off = 0;
            while (off + 32 <= n) {
                const float32x4_t vd = vdupq_n_f32(nx_ld_f16n(p));
                const int8_t *qs = (const int8_t *)(p + 2);
                for (int k = 0; k < 8; k++) {
                    vst1q_f32(dst + off + k * 4, vmulq_f32(nx_i8x4_to_f32(qs + k * 4), vd));
                }
                off += 32;
                p += sizeof(nx_block_q8_0);
            }
            return off == n;
        }
        case NX_TYPE_Q4_K: {
            size_t off = 0;
            while (off + NX_QK_K <= n) {
                const float d = nx_ld_f16n(p);
                const float dmin = nx_ld_f16n(p + 2);
                const uint8_t *scales = p + 4;
                const uint8_t *qs = p + 16;
                for (size_t j = 0; j < 8; j++) {
                    uint8_t sc, mm;
                    nx_scale_min_k4n(j, scales, &sc, &mm);
                    const float32x4_t vdl = vdupq_n_f32(d * (float)sc);
                    const float32x4_t vml = vdupq_n_f32(dmin * (float)mm);
                    const int hi_nib = (j & 1) != 0;
                    const uint8_t *qptr = qs + 32 * (j / 2);
                    float32x4_t w[4];
                    for (int half = 0; half < 2; half++) {
                        nx_unpack16(qptr + half * 16, hi_nib, w);
                        for (int k = 0; k < 4; k++) {
                            vst1q_f32(dst + off + j * 32 + half * 16 + k * 4,
                                      vsubq_f32(vmulq_f32(w[k], vdl), vml));
                        }
                    }
                }
                off += NX_QK_K;
                p += sizeof(nx_block_q4_K);
            }
            return off == n;
        }
        default:
            return false;
    }
}
