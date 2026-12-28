#include "nx_core.h"

#include <math.h>
#include <string.h>

_Static_assert(sizeof(nx_block_q4_0) == 18, "q4_0 block layout");
_Static_assert(sizeof(nx_block_q4_1) == 20, "q4_1 block layout");
_Static_assert(sizeof(nx_block_q5_0) == 22, "q5_0 block layout");
_Static_assert(sizeof(nx_block_q5_1) == 24, "q5_1 block layout");
_Static_assert(sizeof(nx_block_q8_0) == 34, "q8_0 block layout");
_Static_assert(sizeof(nx_block_q4_K) == 144, "q4_K block layout");
_Static_assert(sizeof(nx_block_q5_K) == 176, "q5_K block layout");
_Static_assert(sizeof(nx_block_q8_k_act) == 288, "q8_k_act block layout");
_Static_assert(sizeof(nx_block_q8_0_act) == 40, "q8_0_act block layout");

#define NX_BLOCK_MAX 256

static inline uint16_t nx_ld_u16(const void *p) {
    uint16_t v;
    memcpy(&v, p, sizeof v);
    return v;
}

static inline uint32_t nx_ld_u32(const void *p) {
    uint32_t v;
    memcpy(&v, p, sizeof v);
    return v;
}

static inline float nx_ld_f16(const void *p) {
    return nx_fp16_to_fp32(nx_ld_u16(p));
}

static inline void nx_scale_min_k4(size_t j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)(((q[j + 4] >> 4) & 0x0F) | ((q[j] >> 6) << 4));
    }
}

int nx_dequant_block(int type, const void *src, float *dst) {
    const uint8_t *s = (const uint8_t *)src;

    switch (type) {
        case NX_TYPE_F32: {
            float v;
            memcpy(&v, s, sizeof v);
            dst[0] = v;
            return 1;
        }
        case NX_TYPE_F16:
            dst[0] = nx_ld_f16(s);
            return 1;
        case NX_TYPE_BF16:
            dst[0] = nx_bf16_to_fp32(nx_ld_u16(s));
            return 1;
        case NX_TYPE_Q4_0: {
            const float d = nx_ld_f16(s);
            const uint8_t *qs = s + 2;
            for (int i = 0; i < 16; i++) {
                dst[i] = d * (float)((int)(qs[i] & 0x0F) - 8);
                dst[i + 16] = d * (float)((int)(qs[i] >> 4) - 8);
            }
            return 32;
        }
        case NX_TYPE_Q4_1: {
            const float d = nx_ld_f16(s);
            const float m = nx_ld_f16(s + 2);
            const uint8_t *qs = s + 4;
            for (int i = 0; i < 16; i++) {
                dst[i] = d * (float)(qs[i] & 0x0F) + m;
                dst[i + 16] = d * (float)(qs[i] >> 4) + m;
            }
            return 32;
        }
        case NX_TYPE_Q5_0: {
            const float d = nx_ld_f16(s);
            const uint32_t qh = nx_ld_u32(s + 2);
            const uint8_t *qs = s + 6;
            for (int i = 0; i < 16; i++) {
                const uint32_t x0 = (uint32_t)(qs[i] & 0x0F) | (((qh >> i) & 1u) << 4);
                const uint32_t x1 = (uint32_t)(qs[i] >> 4) | (((qh >> (i + 16)) & 1u) << 4);
                dst[i] = d * (float)((int)x0 - 16);
                dst[i + 16] = d * (float)((int)x1 - 16);
            }
            return 32;
        }
        case NX_TYPE_Q5_1: {
            const float d = nx_ld_f16(s);
            const float m = nx_ld_f16(s + 2);
            const uint32_t qh = nx_ld_u32(s + 4);
            const uint8_t *qs = s + 8;
            for (int i = 0; i < 16; i++) {
                const uint32_t x0 = (uint32_t)(qs[i] & 0x0F) | (((qh >> i) & 1u) << 4);
                const uint32_t x1 = (uint32_t)(qs[i] >> 4) | (((qh >> (i + 16)) & 1u) << 4);
                dst[i] = d * (float)x0 + m;
                dst[i + 16] = d * (float)x1 + m;
            }
            return 32;
        }
        case NX_TYPE_Q8_0: {
            const float d = nx_ld_f16(s);
            const int8_t *qs = (const int8_t *)(s + 2);
            for (int i = 0; i < 32; i++) {
                dst[i] = d * (float)qs[i];
            }
            return 32;
        }
        case NX_TYPE_Q4_K: {
            const float d = nx_ld_f16(s);
            const float dmin = nx_ld_f16(s + 2);
            const uint8_t *scales = s + 4;
            const uint8_t *qs = s + 16;
            for (size_t j = 0; j < 8; j++) {
                uint8_t sc, mm;
                nx_scale_min_k4(j, scales, &sc, &mm);
                const float dl = d * (float)sc;
                const float ml = dmin * (float)mm;
                const uint8_t *q = qs + 32 * (j / 2);
                for (int i = 0; i < 32; i++) {
                    const uint8_t v = q[i];
                    const int lo = (j & 1) != 0 ? (v >> 4) : (v & 0x0F);
                    dst[j * 32 + (size_t)i] = dl * (float)lo - ml;
                }
            }
            return NX_BLOCK_MAX;
        }
        case NX_TYPE_Q5_K: {
            const float d = nx_ld_f16(s);
            const float dmin = nx_ld_f16(s + 2);
            const uint8_t *scales = s + 4;
            const uint8_t *qh = s + 16;
            const uint8_t *qs = s + 48;
            for (size_t j = 0; j < 8; j++) {
                uint8_t sc, mm;
                nx_scale_min_k4(j, scales, &sc, &mm);
                const float dl = d * (float)sc;
                const float ml = dmin * (float)mm;
                const uint8_t *ql = qs + 32 * (j / 2);
                for (int i = 0; i < 32; i++) {
                    const uint8_t v = ql[i];
                    const uint32_t lo = (j & 1) != 0 ? (uint32_t)(v >> 4) : (uint32_t)(v & 0x0F);
                    const uint32_t hi = (uint32_t)((qh[i] >> j) & 1);
                    dst[j * 32 + (size_t)i] = dl * (float)(lo | (hi << 4)) - ml;
                }
            }
            return NX_BLOCK_MAX;
        }
        case NX_TYPE_Q3_K: {
            const float d = nx_ld_f16(s + 108);
            const uint8_t *hmask = s;
            const uint8_t *qs = s + 32;
            const uint8_t *scales = s + 96;
            int32_t sc[16];
            for (size_t j = 0; j < 8; j++) {
                sc[j] = (int32_t)(scales[j] & 0x0F);
                sc[8 + j] = (int32_t)(scales[j] >> 4);
            }
            for (size_t j = 0; j < 4; j++) {
                const uint8_t h = scales[8 + j];
                for (size_t b = 0; b < 4; b++) {
                    sc[4 * b + j] |= (int32_t)(((h >> (2 * b)) & 0x03u) << 4);
                }
            }
            for (size_t j = 0; j < 16; j++) {
                sc[j] -= 32;
            }
            for (size_t group = 0; group < 16; group++) {
                const size_t row = group >> 3;
                const size_t shift = (group >> 1) & 3;
                const size_t byte_off = (group & 1) * 16;
                const float dl = d * (float)sc[group];
                for (size_t k = 0; k < 16; k++) {
                    const int32_t ql =
                        (int32_t)((qs[row * 32 + byte_off + k] >> (2 * shift)) & 0x03);
                    int32_t qh = (int32_t)((hmask[byte_off + k] >> (group >> 1)) & 0x01);
                    qh ^= 1;
                    const int32_t q = ql - (qh << 2);
                    dst[group * 16 + k] = dl * (float)q;
                }
            }
            return NX_BLOCK_MAX;
        }
        default:
            return 0;
    }
}

void nx_scalar_dequantize_row(int type, const void *src, float *dst, size_t n) {
    const size_t bsize = nx_type_size(type);
    const int block = nx_type_block(type);
    if (src == NULL || dst == NULL || block <= 0 || bsize == 0) {
        return;
    }

    const uint8_t *p = (const uint8_t *)src;
    size_t off = 0;
    while (off < n) {
        const int got = nx_dequant_block(type, p, dst + off);
        if (got <= 0) {
            for (size_t i = off; i < n; i++) {
                dst[i] = 0.0f;
            }
            return;
        }
        off += (size_t)got;
        p += bsize;
    }
}

void nx_dequantize_tensor(int type, const void *src, size_t cols, size_t rows, float *dst) {
    const size_t block = (size_t)nx_type_block(type);
    if (block == 0) {
        return;
    }
    const size_t row_bytes = nx_type_size(type) * (cols / block);
    const uint8_t *s = (const uint8_t *)src;
    for (size_t r = 0; r < rows; r++) {
        nx_dequantize_row(type, s + r * row_bytes, dst + r * cols, cols);
    }
}

float nx_row_dot(int type, const void *src, const float *x, size_t n, float *tmp) {
    if (type == NX_TYPE_F32) {
        return nx_dot_f32((const float *)src, x, n);
    }
    if (type == NX_TYPE_BF16) {
        return nx_dot_bf16((const uint16_t *)src, x, n);
    }
    if (type == NX_TYPE_F16) {
        return nx_dot_f16((const uint16_t *)src, x, n);
    }
    if (nx_has_quant_kernel(type)) {
        return nx_quant_row_dot(type, src, x, n);
    }

    const int block = nx_type_block(type);
    if (block <= 0 || tmp == NULL) {
        return 0.0f;
    }
    const size_t bsize = nx_type_size(type);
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

void nx_row_dot_multi(int type, const void *src, const float *x, size_t n_tokens, size_t cols,
                      float *y, size_t y_stride, float *tmp) {
    if (type == NX_TYPE_F32) {
        for (size_t t = 0; t < n_tokens; t++) {
            y[t * y_stride] = nx_dot_f32((const float *)src, x + t * cols, cols);
        }
        return;
    }

    if (type == NX_TYPE_BF16 || type == NX_TYPE_F16) {
        if (n_tokens == 1) {
            y[0] = (type == NX_TYPE_BF16) ? nx_dot_bf16((const uint16_t *)src, x, cols)
                                          : nx_dot_f16((const uint16_t *)src, x, cols);
            return;
        }
        for (size_t t = 0; t < n_tokens; t++) {
            y[t * y_stride] = 0.0f;
        }
        size_t off = 0;
        while (off < cols) {
            const size_t step = (cols - off > NX_BLOCK_MAX) ? NX_BLOCK_MAX : (cols - off);
            if (type == NX_TYPE_BF16) {
                nx_convert_bf16((const uint16_t *)src + off, tmp, step);
            } else {
                nx_convert_f16((const uint16_t *)src + off, tmp, step);
            }
            for (size_t t = 0; t < n_tokens; t++) {
                y[t * y_stride] += nx_dot_f32(tmp, x + t * cols + off, step);
            }
            off += step;
        }
        return;
    }

    if (n_tokens > 1 && nx_has_quant_multi_kernel(type)) {
        nx_quant_row_dot_multi(type, src, x, n_tokens, cols, y, y_stride);
        return;
    }

    for (size_t t = 0; t < n_tokens; t++) {
        y[t * y_stride] = 0.0f;
    }
    if (n_tokens == 1 && nx_has_quant_kernel(type)) {
        y[0] = nx_quant_row_dot(type, src, x, cols);
        return;
    }

    const int block = nx_type_block(type);
    if (block <= 0 || tmp == NULL) {
        return;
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

void nx_quant_row_dot_multi_i16_scalar(int type, const void *src, const int16_t *xq,
                                       const float *sx, size_t n_tokens, size_t cols, float *y,
                                       size_t y_stride, bool accumulate) {
    const size_t bsize = nx_type_size(type);
    for (size_t ti = 0; ti < n_tokens; ti++) {
        const int16_t *xrow = xq + ti * cols;
        const float s = sx[ti];
        const uint8_t *p = (const uint8_t *)src;
        float acc = 0.0f;

        switch (type) {
            case NX_TYPE_Q4_0:
                for (size_t off = 0; off < cols; off += 32, p += bsize) {
                    const float d = nx_ld_f16(p);
                    const uint8_t *qs = p + 2;
                    for (size_t i = 0; i < 32; i++) {
                        const int nib = (i < 16) ? (qs[i] & 0x0F) : (qs[i - 16] >> 4);
                        acc += d * (float)(nib - 8) * (float)xrow[off + i];
                    }
                }
                break;
            case NX_TYPE_Q8_0:
                for (size_t off = 0; off < cols; off += 32, p += bsize) {
                    const float d = nx_ld_f16(p);
                    const int8_t *qs = (const int8_t *)(p + 2);
                    for (size_t i = 0; i < 32; i++) {
                        acc += d * (float)qs[i] * (float)xrow[off + i];
                    }
                }
                break;
            case NX_TYPE_Q4_K:
            case NX_TYPE_Q5_K: {
                const bool is_q5 = (type == NX_TYPE_Q5_K);
                for (size_t off = 0; off < cols; off += 256, p += bsize) {
                    const float d = nx_ld_f16(p);
                    const float dmin = nx_ld_f16(p + 2);
                    const uint8_t *scales = p + 4;
                    const uint8_t *qh = p + 16;
                    const uint8_t *qs = p + (is_q5 ? 48 : 16);
                    for (size_t j = 0; j < 8; j++) {
                        uint8_t sc, mm;
                        nx_scale_min_k4(j, scales, &sc, &mm);
                        const float dl = d * (float)sc;
                        const float ml = dmin * (float)mm;
                        const uint8_t *qptr = qs + 32 * (j / 2);
                        float idot = 0.0f;
                        float sdot = 0.0f;
                        for (size_t i = 0; i < 32; i++) {
                            const uint8_t v = qptr[i];
                            const uint32_t lo = (j & 1) == 0 ? (uint32_t)(v & 0x0F)
                                                             : (uint32_t)(v >> 4);
                            const float q = is_q5
                                                ? (float)(lo | (((uint32_t)(qh[i] >> j) & 1u) << 4))
                                                : (float)lo;
                            const float xv = (float)xrow[off + j * 32 + i];
                            idot += q * xv;
                            sdot += xv;
                        }
                        acc += dl * idot - ml * sdot;
                    }
                }
                break;
            }
            default:
                break;
        }

        float *yp = y + ti * y_stride;
        *yp = accumulate ? (*yp + s * acc) : (s * acc);
    }
}

void nx_quantize_q8_k_scalar(const float *src, nx_block_q8_k_act *dst, size_t n) {
    const size_t nsb = n / NX_QK_K;
    for (size_t sb = 0; sb < nsb; sb++) {
        const float *s = src + sb * NX_QK_K;
        nx_block_q8_k_act *b = dst + sb;
        float amax = 0.0f;
        for (size_t i = 0; i < NX_QK_K; i++) {
            const float a = fabsf(s[i]);
            if (a > amax) {
                amax = a;
            }
        }
        const float d = (amax > 1e-8f) ? (amax / 127.0f) : 0.0f;
        const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        b->d = d;
        b->_pad[0] = 0.0f;
        b->_pad[1] = 0.0f;
        b->_pad[2] = 0.0f;
        for (size_t j = 0; j < 8; j++) {
            int32_t sum = 0;
            for (size_t i = 0; i < 32; i++) {
                float v = nearbyintf(s[j * 32 + i] * inv);
                if (v < -127.0f) v = -127.0f;
                if (v > 127.0f) v = 127.0f;
                const int8_t q = (int8_t)v;
                b->qs[j * 32 + i] = q;
                sum += (int32_t)q;
            }
            b->bsums[j] = (int16_t)sum;
        }
    }
}

void nx_quantize_q8_0_padded_scalar(const float *src, size_t native_n, size_t padded_n,
                                    nx_block_q8_0_act *dst) {
    const size_t nb = padded_n / NX_QK4_0;
    for (size_t bi = 0; bi < nb; bi++) {
        const size_t off = bi * NX_QK4_0;
        nx_block_q8_0_act *b = dst + bi;
        if (off >= native_n) {
            memset(b, 0, sizeof(*b));
            continue;
        }
        float vals[NX_QK4_0];
        const size_t take = (off + NX_QK4_0 <= native_n) ? NX_QK4_0 : (native_n - off);
        for (size_t i = 0; i < take; i++) {
            vals[i] = src[off + i];
        }
        for (size_t i = take; i < NX_QK4_0; i++) {
            vals[i] = 0.0f;
        }
        float amax = 0.0f;
        for (size_t i = 0; i < NX_QK4_0; i++) {
            const float a = fabsf(vals[i]);
            if (a > amax) {
                amax = a;
            }
        }
        const float d = (amax > 1e-8f) ? (amax / 127.0f) : 0.0f;
        const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        int32_t sum = 0;
        for (size_t i = 0; i < NX_QK4_0; i++) {
            float v = nearbyintf(vals[i] * inv);
            if (v < -127.0f) v = -127.0f;
            if (v > 127.0f) v = 127.0f;
            const int8_t q = (int8_t)v;
            b->qs[i] = q;
            sum += (int32_t)q;
        }
        b->d = d;
        b->d_sum8 = 8.0f * d * (float)sum;
    }
}

static float nx_quant_row_dot_q8_scalar(int type, const void *src, const void *xq, size_t cols) {
    const uint8_t *p = (const uint8_t *)src;
    float acc = 0.0f;
    switch (type) {
        case NX_TYPE_Q4_0: {
            const nx_block_q8_0_act *xb = (const nx_block_q8_0_act *)xq;
            const size_t nb = cols / NX_QK4_0;
            for (size_t b = 0; b < nb; b++, p += sizeof(nx_block_q4_0)) {
                const float dw = nx_ld_f16(p);
                const uint8_t *qs = p + 2;
                int32_t isum = 0;
                for (size_t i = 0; i < 16; i++) {
                    isum += (int32_t)(qs[i] & 0x0F) * (int32_t)xb[b].qs[i];
                    isum += (int32_t)(qs[i] >> 4) * (int32_t)xb[b].qs[i + 16];
                }
                acc += dw * xb[b].d * (float)isum - dw * xb[b].d_sum8;
            }
            break;
        }
        case NX_TYPE_Q8_0: {
            const nx_block_q8_0_act *xb = (const nx_block_q8_0_act *)xq;
            const size_t nb = cols / NX_QK8_0;
            for (size_t b = 0; b < nb; b++, p += sizeof(nx_block_q8_0)) {
                const float dw = nx_ld_f16(p);
                const int8_t *qs = (const int8_t *)(p + 2);
                int32_t isum = 0;
                for (size_t i = 0; i < 32; i++) {
                    isum += (int32_t)qs[i] * (int32_t)xb[b].qs[i];
                }
                acc += dw * xb[b].d * (float)isum;
            }
            break;
        }
        case NX_TYPE_Q4_K:
        case NX_TYPE_Q5_K: {
            const bool is_q5 = (type == NX_TYPE_Q5_K);
            const size_t bsize = is_q5 ? sizeof(nx_block_q5_K) : sizeof(nx_block_q4_K);
            const nx_block_q8_k_act *xb = (const nx_block_q8_k_act *)xq;
            const size_t nsb = cols / NX_QK_K;
            for (size_t sb = 0; sb < nsb; sb++, p += bsize) {
                const float dw = nx_ld_f16(p);
                const float dmin = nx_ld_f16(p + 2);
                const uint8_t *scales = p + 4;
                const uint8_t *qh = p + 16;
                const uint8_t *qs = p + (is_q5 ? 48 : 16);
                int32_t sumi = 0;
                int32_t sum_m = 0;
                for (size_t j = 0; j < 8; j++) {
                    uint8_t sc, mm;
                    nx_scale_min_k4(j, scales, &sc, &mm);
                    const uint8_t *qptr = qs + 32 * (j / 2);
                    int32_t dot = 0;
                    for (size_t i = 0; i < 32; i++) {
                        const uint8_t v = qptr[i];
                        uint32_t q = (j & 1) == 0 ? (uint32_t)(v & 0x0F) : (uint32_t)(v >> 4);
                        if (is_q5) {
                            q |= ((uint32_t)(qh[i] >> j) & 1u) << 4;
                        }
                        dot += (int32_t)q * (int32_t)xb[sb].qs[j * 32 + i];
                    }
                    sumi += (int32_t)sc * dot;
                    sum_m += (int32_t)mm * (int32_t)xb[sb].bsums[j];
                }
                acc += dw * xb[sb].d * (float)sumi - dmin * xb[sb].d * (float)sum_m;
            }
            break;
        }
        default:
            break;
    }
    return acc;
}

void nx_quant_rows_q8_scalar(int type, const void *src, size_t row_bytes, const void *xq,
                             size_t n_rows, size_t cols, float *y, const float *bias,
                             bool accumulate) {
    const uint8_t *base = (const uint8_t *)src;
    for (size_t r = 0; r < n_rows; r++) {
        const float v = nx_quant_row_dot_q8_scalar(type, base + r * row_bytes, xq, cols) +
                        (bias ? bias[r] : 0.0f);
        y[r] = accumulate ? (y[r] + v) : v;
    }
}

void nx_quant_gemm_q8_scalar(int type, const void *src, size_t row_bytes, const void *xq,
                             size_t x_stride_bytes, size_t n_tokens, size_t n_rows, size_t cols,
                             float *y, size_t y_stride, const float *bias, bool accumulate) {
    const uint8_t *base = (const uint8_t *)src;
    const uint8_t *xb = (const uint8_t *)xq;
    for (size_t t = 0; t < n_tokens; t++) {
        const void *xt = xb + t * x_stride_bytes;
        float *yt = y + t * y_stride;
        for (size_t r = 0; r < n_rows; r++) {
            const float v = nx_quant_row_dot_q8_scalar(type, base + r * row_bytes, xt, cols) +
                            (bias ? bias[r] : 0.0f);
            yt[r] = accumulate ? (yt[r] + v) : v;
        }
    }
}
