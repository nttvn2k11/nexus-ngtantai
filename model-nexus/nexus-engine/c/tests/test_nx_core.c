#include "nx_core.h"
#include "nx_internal.h"

#if defined(__aarch64__)
#define nx_set_fast nx_set_neon
#else
#define nx_set_fast nx_set_avx2
#endif

static int nx_test_fast_ok(void) {
    return nx_avx2_ok() || nx_neon_ok();
}

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_fail = 0;
static int g_checks = 0;

#define CHECK(cond, ...)                                            \
    do {                                                            \
        g_checks++;                                                 \
        if (!(cond)) {                                              \
            g_fail++;                                               \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);             \
            printf(__VA_ARGS__);                                    \
            printf("\n");                                           \
        }                                                           \
    } while (0)

#include <time.h>

static double now_s(void) {
    return (double)clock() / (double)CLOCKS_PER_SEC;
}

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint64_t rng_next(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return g_rng;
}
static float rnd_f32(float scale) {
    return ((float)((double)(rng_next() >> 11) / 9007199254740992.0) - 0.5f) * scale;
}
static float *alloc_f32(size_t n) { return (float *)calloc(n ? n : 1, sizeof(float)); }

static uint16_t ref_f32_to_f16(float f) {
    const double d = (double)f;
    uint32_t bits;
    memcpy(&bits, &f, 4);
    const int sign = (bits >> 31) ? 1 : 0;
    if (isnan(d)) {
        return (uint16_t)((sign << 15) | 0x7E00u | (uint16_t)((bits & 0x1FFF) ? 1 : 0));
    }
    double m = d;
    if (m < 0) {
        m = -m;
    }
    if (m == 0.0) {
        return (uint16_t)(sign << 15);
    }
    if (m >= 65520.0) {
        return (uint16_t)((sign << 15) | 0x7C00u);
    }
    if (m < 6.103515625e-05) {
        const double q = m / 5.960464477539063e-08;
        const double r = nearbyint(q);
        return (uint16_t)((sign << 15) | (uint16_t)r);
    }
    int e = 0;
    double mm = m;
    while (mm >= 2.0) {
        mm /= 2.0;
        e++;
    }
    while (mm < 1.0) {
        mm *= 2.0;
        e--;
    }
    double frac = nearbyint((mm - 1.0) * 1024.0);
    if (frac >= 1024.0) {
        frac = 0.0;
        e++;
    }
    if (e > 15) {
        return (uint16_t)((sign << 15) | 0x7C00u);
    }
    return (uint16_t)((sign << 15) | (uint16_t)((e + 15) << 10) | (uint16_t)frac);
}

static void test_fp16(void) {
    for (uint32_t h = 0; h < 65536u; h++) {
        if ((h & 0x7C00u) == 0x7C00u) {
            continue;
        }
        const float f = nx_fp16_to_fp32((uint16_t)h);
        const uint16_t back = nx_fp32_to_fp16(f);
        CHECK(back == (uint16_t)h, "f16 roundtrip h=0x%04x -> %g -> 0x%04x", h, f, back);
    }
    CHECK(nx_fp32_to_fp16(0.0f) == 0x0000, "f16 +0");
    CHECK(nx_fp32_to_fp16(-0.0f) == 0x8000, "f16 -0");
    CHECK(nx_fp32_to_fp16(1.0f) == 0x3C00, "f16 1.0");
    CHECK(nx_fp32_to_fp16(-2.0f) == 0xC000, "f16 -2.0");
    CHECK(nx_fp32_to_fp16(65504.0f) == 0x7BFF, "f16 max finite");
    CHECK(nx_fp32_to_fp16(65520.0f) == 0x7C00, "f16 overflow -> inf");
    CHECK(nx_fp32_to_fp16(6.103515625e-05f) == 0x0400, "f16 2^-14");
    CHECK(nx_fp32_to_fp16(5.960464477539063e-08f) == 0x0001, "f16 min subnormal");

    for (int i = 0; i < 200000; i++) {
        uint32_t bits = (uint32_t)rng_next();
        float f;
        memcpy(&f, &bits, 4);
        if (isnan(f)) {
            continue;
        }
        const uint16_t got = nx_fp32_to_fp16(f);
        const uint16_t want = ref_f32_to_f16(f);
        CHECK(got == want, "f16 f32=%.9g got=0x%04x want=0x%04x", f, got, want);
        if (g_fail > 4) {
            return;
        }
    }

    CHECK(nx_fp32_to_bf16(1.0f) == 0x3F80, "bf16 1.0");
    CHECK(nx_bf16_to_fp32(0x3F80) == 1.0f, "bf16 1.0 back");
    for (int i = 0; i < 100000; i++) {
        uint16_t h = (uint16_t)rng_next();
        const float f = nx_bf16_to_fp32(h);
        CHECK(nx_fp32_to_bf16(f) == h, "bf16 roundtrip h=0x%04x", h);
    }
}

static void test_dots(void) {
    for (size_t n = 0; n <= 300; n++) {
        float *a = alloc_f32(n), *b = alloc_f32(n), *c = alloc_f32(n);
        uint16_t *h = (uint16_t *)calloc(n ? n : 1, 2);
        uint16_t *hb = (uint16_t *)calloc(n ? n : 1, 2);
        double want = 0.0, want_self = 0.0;
        for (size_t i = 0; i < n; i++) {
            a[i] = rnd_f32(2.0f);
            b[i] = rnd_f32(2.0f);
            h[i] = nx_fp32_to_fp16(a[i]);
            hb[i] = nx_fp32_to_bf16(b[i]);
            c[i] = nx_fp16_to_fp32(h[i]);
            want += (double)a[i] * (double)b[i];
            want_self += (double)c[i] * (double)c[i];
        }
        const double got = nx_dot_f32(a, b, n);
        const double tol = 1e-5 * (1.0 + fabs(want));
        CHECK(fabs(got - want) <= tol, "dot_f32 n=%zu got=%g want=%g", n, got, want);

        double want_h = 0.0;
        for (size_t i = 0; i < n; i++) {
            want_h += (double)c[i] * (double)b[i];
        }
        const double got_h = nx_dot_f16(h, b, n);
        CHECK(fabs(got_h - want_h) <= tol * 4.0, "dot_f16 n=%zu got=%g want=%g", n, got_h, want_h);

        const double got_s = nx_dot_f16_self(h, n);
        CHECK(fabs(got_s - want_self) <= tol * 4.0, "dot_f16_self n=%zu", n);

        double want_b = 0.0;
        for (size_t i = 0; i < n; i++) {
            want_b += (double)nx_bf16_to_fp32(hb[i]) * (double)b[i];
        }
        const double got_b = nx_dot_bf16(hb, b, n);
        CHECK(fabs(got_b - want_b) <= 1e-4 * (1.0 + fabs(want_b)),
              "dot_bf16 n=%zu got=%g want=%g", n, got_b, want_b);

        free(a);
        free(b);
        free(c);
        free(h);
        free(hb);
    }

    for (int g = 1; g <= 8; g++) {
        for (size_t dim = 1; dim <= 40; dim += 3) {
            uint16_t *k = (uint16_t *)calloc(dim, 2);
            float *q = alloc_f32(dim * (size_t)g);
            float *sc = alloc_f32((size_t)g);
            float *out = alloc_f32(dim * (size_t)g);
            float *sc_ref = alloc_f32((size_t)g);
            float *out_ref = alloc_f32(dim * (size_t)g);
            for (size_t i = 0; i < dim; i++) {
                k[i] = nx_fp32_to_fp16(rnd_f32(1.0f));
            }
            for (size_t i = 0; i < dim * (size_t)g; i++) {
                q[i] = rnd_f32(1.0f);
                out_ref[i] = rnd_f32(1.0f);
            }
            memcpy(out, out_ref, dim * (size_t)g * sizeof(float));
            for (int h = 0; h < g; h++) {
                sc_ref[h] = rnd_f32(1.0f);
            }
            nx_dot_f16_group(k, q, dim, sc, g);
            nx_axpy_f16_group(k, sc_ref, out, dim, g);
            for (int h = 0; h < g; h++) {
                double want_g = 0.0;
                for (size_t i = 0; i < dim; i++) {
                    want_g += (double)nx_fp16_to_fp32(k[i]) * (double)q[h * dim + i];
                }
                CHECK(fabs((double)sc[h] - want_g) <= 1e-4 * (1.0 + fabs(want_g)),
                      "dot_f16_group g=%d dim=%zu h=%d", g, dim, h);
                for (size_t i = 0; i < dim; i++) {
                    const double want_o = (double)out_ref[h * dim + i] +
                                          (double)sc_ref[h] * (double)nx_fp16_to_fp32(k[i]);
                    CHECK(fabs((double)out[h * dim + i] - want_o) <= 1e-4 * (1.0 + fabs(want_o)),
                          "axpy_f16_group g=%d dim=%zu h=%d i=%zu", g, dim, h, i);
                }
            }
            free(k);
            free(q);
            free(sc);
            free(out);
            free(sc_ref);
            free(out_ref);
        }
    }
}

static void test_elementwise(void) {
    for (size_t n = 1; n <= 129; n += 7) {
        float *x = alloc_f32(n), *y = alloc_f32(n);

        for (size_t i = 0; i < n; i++) {
            x[i] = 4.0f * rnd_f32(10.0f);
        }
        memcpy(y, x, n * sizeof(float));
        nx_softmax(y, n);
        float sum = 0.0f, maxv = -INFINITY;
        for (size_t i = 0; i < n; i++) {
            sum += y[i];
            if (y[i] > maxv) {
                maxv = y[i];
            }
        }
        CHECK(fabsf(sum - 1.0f) < 2e-6f, "softmax n=%zu sum=%g", n, sum);
        float *yr = alloc_f32(n);
        memcpy(yr, x, n * sizeof(float));
        nx_softmax_ref(yr, n);
        for (size_t i = 0; i < n; i++) {
            CHECK(fabsf(y[i] - yr[i]) <= 2e-6f + 2e-6f * fabsf(yr[i]),
                  "softmax parity n=%zu i=%zu", n, i);
        }

        float *g = alloc_f32(n), *up = alloc_f32(n), *g_ref = alloc_f32(n);
        for (size_t i = 0; i < n; i++) {
            g[i] = 4.0f * rnd_f32(10.0f);
            up[i] = rnd_f32(2.0f);
            g_ref[i] = g[i];
        }
        nx_silu(g, n);
        for (size_t i = 0; i < n; i++) {
            const float want = g_ref[i] / (1.0f + expf(-g_ref[i]));
            CHECK(fabsf(g[i] - want) <= 2e-6f + 2e-6f * fabsf(want), "silu n=%zu i=%zu", n, i);
        }
        memcpy(g, g_ref, n * sizeof(float));
        nx_swiglu(g, up, n);
        for (size_t i = 0; i < n; i++) {
            const float want = (g_ref[i] / (1.0f + expf(-g_ref[i]))) * up[i];
            CHECK(fabsf(g[i] - want) <= 2e-6f + 2e-6f * fabsf(want), "swiglu n=%zu i=%zu", n, i);
        }
        free(g);
        free(up);
        free(g_ref);

        for (size_t hd = 2; hd <= 130; hd += 16) {
            float *v = alloc_f32(hd), *v_ref = alloc_f32(hd);
            float *cos_t = alloc_f32(hd), *sin_t = alloc_f32(hd);
            const size_t half = hd / 2;
            for (size_t i = 0; i < hd; i++) {
                v[i] = rnd_f32(2.0f);
            }
            for (size_t i = 0; i < half; i++) {
                const double ang = 0.37 * (double)i;
                cos_t[i] = (float)cos(ang);
                sin_t[i] = (float)sin(ang);
            }
            memcpy(v_ref, v, hd * sizeof(float));
            nx_rope_apply(v, hd, cos_t, sin_t);
            for (size_t i = 0; i < half; i++) {
                const float want0 = v_ref[i] * cos_t[i] - v_ref[i + half] * sin_t[i];
                const float want1 = v_ref[i + half] * cos_t[i] + v_ref[i] * sin_t[i];
                CHECK(fabsf(v[i] - want0) <= 2e-6f * (1.0f + fabsf(want0)), "rope lo hd=%zu", hd);
                CHECK(fabsf(v[i + half] - want1) <= 2e-6f * (1.0f + fabsf(want1)), "rope hi hd=%zu",
                      hd);
            }
            free(v);
            free(v_ref);
            free(cos_t);
            free(sin_t);
        }

        free(x);
        free(y);
        free(yr);
    }

    {
        const size_t n = 777;
        float *src = alloc_f32(n);
        uint16_t *want = (uint16_t *)calloc(n, 2);
        uint16_t *got = (uint16_t *)calloc(n, 2);
        for (size_t i = 0; i < n; i++) {
            src[i] = rnd_f32(200.0f);
            want[i] = nx_fp32_to_fp16(src[i]);
        }
        nx_f32_to_f16_bulk(src, got, n);
        CHECK(memcmp(want, got, n * 2) == 0, "f32_to_f16 bulk");
        free(src);
        free(want);
        free(got);
    }

    {
        const size_t n = 1000;
        float *src = alloc_f32(n);
        int8_t *q8 = (int8_t *)calloc(n, 1);
        int16_t *q16 = (int16_t *)calloc(n, 2);
        float max = 0.0f;
        for (size_t i = 0; i < n; i++) {
            src[i] = rnd_f32(10.0f);
            if (fabsf(src[i]) > max) {
                max = fabsf(src[i]);
            }
        }
        const float s8 = nx_quantize_i8(src, q8, n);
        const float s16 = nx_quantize_i16(src, q16, n);
        CHECK(fabsf(s8 - max / 127.0f) <= 1e-6f * max, "quantize_i8 scale");
        CHECK(fabsf(s16 - max / 32767.0f) <= 1e-6f * max, "quantize_i16 scale");
        for (size_t i = 0; i < n; i++) {
            CHECK(abs((int)q8[i]) <= 127, "quantize_i8 range");
            CHECK(abs((int)q16[i]) <= 32767, "quantize_i16 range");
            CHECK(fabsf((float)q8[i] * s8 - src[i]) <= s8, "quantize_i8 step");
        }
        free(src);
        free(q8);
        free(q16);
    }
}

typedef struct {
    int type;
    size_t cols;
    const char *name;
} quant_shape;

static void fill_blocks(int type, uint8_t *raw, size_t cols) {
    const size_t bsize = nx_type_size(type);
    const int block = nx_type_block(type);
    const size_t nblocks = cols / (size_t)block;
    for (size_t b = 0; b < nblocks; b++) {
        uint8_t *p = raw + b * bsize;
        for (size_t i = 0; i < bsize; i++) {
            p[i] = (uint8_t)(rng_next() & 0xFF);
        }
        const uint16_t d = nx_fp32_to_fp16(0.001f + 0.02f * (float)(rng_next() % 100) / 100.0f);
        memcpy(p, &d, 2);
        if (type == NX_TYPE_Q4_K || type == NX_TYPE_Q5_K) {
            const uint16_t dmin =
                nx_fp32_to_fp16(0.0005f + 0.001f * (float)(rng_next() % 10) / 10.0f);
            memcpy(p + 2, &dmin, 2);
        }
    }
}

static void test_quant(const quant_shape *shape) {
    const int type = shape->type;
    const size_t cols = shape->cols;
    const size_t block = (size_t)nx_type_block(type);
    const size_t bsize = nx_type_size(type);
    const size_t row_bytes = bsize * (cols / block);

    for (size_t rows = 1; rows <= 9; rows += 4) {
        uint8_t *raw = (uint8_t *)malloc(row_bytes * rows);
        fill_blocks(type, raw, cols);
        for (size_t r = 1; r < rows; r++) {
            memcpy(raw + r * row_bytes, raw, row_bytes);
        }

        float *x = alloc_f32(cols);
        for (size_t i = 0; i < cols; i++) {
            x[i] = rnd_f32(1.0f);
        }

        float *deq = alloc_f32(cols);
        nx_dequantize_row(type, raw, deq, cols);
        if (nx_test_fast_ok()) {
            float *deq_ref = alloc_f32(cols);
            nx_set_fast(0);
            nx_dequantize_row(type, raw, deq_ref, cols);
            nx_set_fast(1);
            for (size_t i = 0; i < cols; i++) {
                CHECK(fabsf(deq[i] - deq_ref[i]) <= 1e-5f * (1.0f + fabsf(deq_ref[i])),
                      "%s dequant parity i=%zu got=%g ref=%g", shape->name, i,
                      (double)deq[i], (double)deq_ref[i]);
            }
            free(deq_ref);
        }
        double want = 0.0;
        for (size_t i = 0; i < cols; i++) {
            want += (double)deq[i] * (double)x[i];
        }

        const double got = nx_quant_row_dot(type, raw, x, cols);
        CHECK(fabs(got - want) <= 1e-4 * (1.0 + fabs(want)), "%s single dot got=%g want=%g",
              shape->name, got, want);

        {
            static const size_t widths[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16 };
            for (size_t wi = 0; wi < sizeof widths / sizeof widths[0]; wi++) {
                const size_t nt = widths[wi];
                float *xt = alloc_f32(cols * nt);
                float *y = alloc_f32(nt);
                for (size_t t = 0; t < nt; t++) {
                    for (size_t i = 0; i < cols; i++) {
                        xt[t * cols + i] = rnd_f32(1.0f);
                    }
                }
                nx_quant_row_dot_multi(type, raw, xt, nt, cols, y, 1);
                for (size_t t = 0; t < nt; t++) {
                    const double want_t = nx_quant_row_dot(type, raw, xt + t * cols, cols);
                    CHECK(fabs((double)y[t] - want_t) <= 1e-4 * (1.0 + fabs(want_t)),
                          "%s nt=%zu t=%zu got=%g want=%g", shape->name, nt, t,
                          (double)y[t], want_t);
                }
                free(xt);
                free(y);
            }
        }

        {
            int16_t *xq = (int16_t *)calloc(cols, 2);
            const float xs = nx_quantize_i16(x, xq, cols);
            float got1 = 0.0f;
            nx_quant_rows_i16(type, raw, xq, xs, 1, cols, &got1, false);
            CHECK(fabs((double)got1 - want) <= 2e-3 * (1.0 + fabs(want)),
                  "%s i16 single got=%g want=%g", shape->name, (double)got1, want);

            float *ys = alloc_f32(rows);
            nx_quant_rows_i16(type, raw, xq, xs, rows, cols, ys, false);
            for (size_t r = 0; r < rows; r++) {
                CHECK(fabs((double)ys[r] - (double)got1) <= 1e-5 * (1.0 + fabs((double)got1)),
                      "%s i16 rows r=%zu got=%g want=%g", shape->name, r, (double)ys[r],
                      (double)got1);
            }

            {
                static const size_t widths_i16[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16 };
                int16_t *xq2 = (int16_t *)calloc(cols * 16, 2);
                float sc[16];
                float *y2 = alloc_f32(16);
                for (size_t w = 0; w < sizeof widths_i16 / sizeof widths_i16[0]; w++) {
                    const size_t nt = widths_i16[w];
                    for (size_t t = 0; t < nt; t++) {
                        for (size_t i = 0; i < cols; i++) {
                            xq2[t * cols + i] = (int16_t)(rng_next() % 4001) - 2000;
                        }
                        sc[t] = 1.0f / 2048.0f;
                    }
                    nx_quant_row_dot_multi_i16(type, raw, xq2, sc, nt, cols, y2, 1, false);
                    for (size_t t = 0; t < nt; t++) {
                        float one = 0.0f;
                        nx_quant_row_dot_multi_i16(type, raw, xq2 + t * cols, sc + t, 1, cols,
                                                   &one, 1, false);
                        CHECK(fabsf(y2[t] - one) <= 1e-5f * (1.0f + fabsf(one)),
                              "%s i16 nt=%zu t=%zu %g vs %g", shape->name, nt, t,
                              (double)y2[t], (double)one);
                    }
                }
                free(xq2);
                free(y2);
            }

            if (type == NX_TYPE_Q4_0) {
                const size_t np = 4;
                const size_t nt = 2 * np;
                int16_t *xq2 = (int16_t *)calloc(cols * nt, 2);
                float *sc2 = alloc_f32(nt);
                int16_t *xp = (int16_t *)calloc(cols * nt, 2);
                float *y2 = alloc_f32(nt);
                for (size_t t = 0; t < nt; t++) {
                    for (size_t i = 0; i < cols; i++) {
                        xq2[t * cols + i] = (int16_t)(rng_next() % 2000) - 1000;
                    }
                    sc2[t] = 1.0f / 1000.0f;
                }
                nx_pack_pairs_i16(xq2, nt, cols, xp);
                float *want2 = alloc_f32(nt);
                for (size_t t = 0; t < nt; t++) {
                    nx_quant_row_dot_multi_i16(type, raw, xq2 + t * cols, sc2 + t, 1, cols,
                                               want2 + t, 1, false);
                }
                nx_quant_pairs_i16(type, raw, xp, cols * 2, xq2, sc2, np, cols, y2, 1, false);
                for (size_t t = 0; t < nt; t++) {
                    CHECK(fabs((double)y2[t] - (double)want2[t]) <= 1e-5 * (1.0 + fabs((double)want2[t])),
                          "%s pairs t=%zu got=%g want=%g", shape->name, t, (double)y2[t],
                          (double)want2[t]);
                }
                if (nx_pairs_kernel_ok(type)) {
                    float *y3 = alloc_f32(nt * rows);
                    const bool ok = nx_quant_pairs_rows_i16(type, raw, row_bytes, xp, cols * 2,
                                                           sc2, rows, cols, y3, rows, false);
                    CHECK(ok, "%s pairs_rows reported unavailable", shape->name);
                    for (size_t r = 0; r < rows; r++) {
                        for (size_t t = 0; t < nt; t++) {
                            const float a = y3[t * rows + r];
                            const float b = y3[t * rows];
                            CHECK(fabsf(a - b) <= 1e-4f * (1.0f + fabsf(b)),
                                  "%s pairs_rows t=%zu r=%zu %g vs %g", shape->name, t, r, a, b);
                        }
                    }
                    free(y3);
                }
                free(xq2);
                free(sc2);
                free(xp);
                free(y2);
                free(want2);
            }
            free(xq);
            free(ys);
        }

        {
            const int is_k = (type == NX_TYPE_Q4_K || type == NX_TYPE_Q5_K);
            const size_t x_stride = is_k ? (cols / NX_QK_K) * sizeof(nx_block_q8_k_act)
                                         : (cols / NX_QK4_0) * sizeof(nx_block_q8_0_act);
            uint8_t *xq1 = (uint8_t *)calloc(1, x_stride);
            if (is_k) {
                nx_quantize_q8_k(x, (nx_block_q8_k_act *)xq1, cols);
            } else {
                nx_quantize_q8_0_padded(x, cols, cols, (nx_block_q8_0_act *)xq1);
            }
            float *bias = alloc_f32(rows);
            for (size_t r = 0; r < rows; r++) {
                bias[r] = 0.125f * (float)(r + 1);
            }
            float *ys = alloc_f32(rows);
            nx_quant_rows_q8(type, raw, row_bytes, xq1, rows, cols, ys, NULL, false);
            double want_q8 = 0.0;
            double l1_wx = 0.0;
            for (size_t i = 0; i < cols; i++) {
                float xv;
                if (is_k) {
                    const nx_block_q8_k_act *kb = (const nx_block_q8_k_act *)xq1 + (i / NX_QK_K);
                    xv = (float)kb->qs[i % NX_QK_K] * kb->d;
                } else {
                    const nx_block_q8_0_act *qb = (const nx_block_q8_0_act *)xq1 + (i / NX_QK4_0);
                    xv = (float)qb->qs[i % NX_QK4_0] * qb->d;
                }
                want_q8 += (double)deq[i] * (double)xv;
                l1_wx += fabs((double)deq[i]) * fabs((double)x[i]);
            }
            CHECK(fabs((double)ys[0] - want_q8) <= 1e-4 * (1.0 + fabs(want_q8)),
                  "%s q8 exact got=%g want_q8=%g", shape->name, (double)ys[0], want_q8);
            CHECK(fabs((double)ys[0] - want) <= 1e-2 * (1.0 + l1_wx),
                  "%s q8 f32-acc got=%g want=%g l1=%g", shape->name, (double)ys[0], want, l1_wx);
            for (size_t r = 1; r < rows; r++) {
                CHECK(fabsf(ys[r] - ys[0]) <= 1e-5f * (1.0f + fabsf(ys[0])),
                      "%s q8 rows r=%zu got=%g want=%g", shape->name, r, (double)ys[r],
                      (double)ys[0]);
            }
            float *ys_acc = alloc_f32(rows);
            float *ys_ref = alloc_f32(rows);
            for (size_t r = 0; r < rows; r++) {
                ys_acc[r] = 0.5f * (float)r;
                ys_ref[r] = ys_acc[r];
            }
            nx_quant_rows_q8(type, raw, row_bytes, xq1, rows, cols, ys_acc, bias, true);
            nx_set_fast(0);
            nx_quant_rows_q8(type, raw, row_bytes, xq1, rows, cols, ys_ref, bias, true);
            nx_set_fast(1);
            for (size_t r = 0; r < rows; r++) {
                CHECK(fabsf(ys_acc[r] - ys_ref[r]) <= 1e-4f * (1.0f + fabsf(ys_ref[r])),
                      "%s q8 rows scalar parity r=%zu %g vs %g", shape->name, r,
                      (double)ys_acc[r], (double)ys_ref[r]);
            }

            static const size_t widths_q8[] = { 1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 17 };
            uint8_t *xqt = (uint8_t *)calloc(17, x_stride);
            float *xf = alloc_f32(17 * cols);
            for (size_t t = 0; t < 17; t++) {
                for (size_t i = 0; i < cols; i++) {
                    xf[t * cols + i] = rnd_f32(1.0f);
                }
                if (is_k) {
                    nx_quantize_q8_k(xf + t * cols,
                                     (nx_block_q8_k_act *)(xqt + t * x_stride), cols);
                } else {
                    nx_quantize_q8_0_padded(xf + t * cols, cols, cols,
                                            (nx_block_q8_0_act *)(xqt + t * x_stride));
                }
            }
            float *yg = alloc_f32(17 * rows);
            float *yref = alloc_f32(17 * rows);
            for (size_t wi = 0; wi < sizeof widths_q8 / sizeof widths_q8[0]; wi++) {
                const size_t nt = widths_q8[wi];
                for (size_t i = 0; i < nt * rows; i++) {
                    yg[i] = 0.25f;
                    yref[i] = 0.25f;
                }
                nx_quant_gemm_q8(type, raw, row_bytes, xqt, x_stride, nt, rows, cols, yg, rows,
                                 bias, true);
                for (size_t t = 0; t < nt; t++) {
                    nx_quant_rows_q8(type, raw, row_bytes, xqt + t * x_stride, rows, cols,
                                     yref + t * rows, bias, true);
                    for (size_t r = 0; r < rows; r++) {
                        const float a = yg[t * rows + r];
                        const float b = yref[t * rows + r];
                        CHECK(fabsf(a - b) <= 1e-4f * (1.0f + fabsf(b)),
                              "%s q8 gemm vs decode nt=%zu t=%zu r=%zu %g vs %g",
                              shape->name, nt, t, r, (double)a, (double)b);
                    }
                }
            }
            free(xq1);
            free(bias);
            free(ys);
            free(ys_acc);
            free(ys_ref);
            free(xqt);
            free(xf);
            free(yg);
            free(yref);
        }

        free(deq);
        free(x);
        free(raw);
    }
}

static void bench_quant(int type, size_t cols, size_t rows, double *gbs, double *gmacs) {
    const size_t block = (size_t)nx_type_block(type);
    const size_t row_bytes = nx_type_size(type) * (cols / block);
    uint8_t *raw = (uint8_t *)malloc(row_bytes * rows);
    fill_blocks(type, raw, cols);
    float *x = alloc_f32(cols);
    for (size_t i = 0; i < cols; i++) {
        x[i] = rnd_f32(1.0f);
    }
    int16_t *xq = (int16_t *)calloc(cols, 2);
    const float xs = nx_quantize_i16(x, xq, cols);
    float *y = alloc_f32(rows);

    nx_quant_rows_i16(type, raw, xq, xs, rows, cols, y, false);
    const int reps = 3;
    double best = 1e9;
    for (int r = 0; r < reps; r++) {
        const double t0 = now_s();
        nx_quant_rows_i16(type, raw, xq, xs, rows, cols, y, false);
        const double dt = now_s() - t0;
        if (dt < best) {
            best = dt;
        }
    }
    *gbs = (double)(row_bytes * rows) / best / 1e9;
    *gmacs = (double)(rows * cols) / best / 1e9;
    free(raw);
    free(x);
    free(xq);
    free(y);
}

static void bench_many(int type, size_t cols, size_t rows, size_t nt, double *gbs,
                       double *gmacs) {
    const size_t block = (size_t)nx_type_block(type);
    const size_t row_bytes = nx_type_size(type) * (cols / block);
    uint8_t *raw = (uint8_t *)malloc(row_bytes * rows);
    fill_blocks(type, raw, cols);
    float *xt = alloc_f32(cols * nt);
    for (size_t i = 0; i < cols * nt; i++) {
        xt[i] = rnd_f32(1.0f);
    }
    float *y = alloc_f32(nt);

    nx_quant_row_dot_multi(type, raw, xt, nt, cols, y, 1);
    const int reps = 3;
    double best = 1e9;
    for (int r = 0; r < reps; r++) {
        const double t0 = now_s();
        for (size_t row = 0; row < rows; row++) {
            nx_quant_row_dot_multi(type, raw + row * row_bytes, xt, nt, cols, y, 1);
        }
        const double dt = now_s() - t0;
        if (dt < best) {
            best = dt;
        }
    }
    *gbs = (double)(row_bytes * rows) / best / 1e9;
    *gmacs = (double)(rows * cols * nt) / best / 1e9;
    free(raw);
    free(xt);
    free(y);
}

int main(int argc, char **argv) {
    nx_init();
    printf("nx_core: avx2=%d row_tile=%d pair_row_tile=%d prefetch=%d pairs_tile=%d\n",
           nx_config()->avx2, nx_config()->row_tile, nx_config()->pair_row_tile,
           nx_config()->prefetch_bytes, nx_config()->pairs_tile);

    test_fp16();
    test_dots();
    test_elementwise();

    const quant_shape shapes[] = {
        {NX_TYPE_Q4_0, 2368, "Q4_0/2368"},
        {NX_TYPE_Q4_0, 2560, "Q4_0/2560"},
        {NX_TYPE_Q8_0, 2560, "Q8_0/2560"},
        {NX_TYPE_Q4_K, 512, "Q4_K/512"},
        {NX_TYPE_Q4_K, 2560, "Q4_K/2560"},
        {NX_TYPE_Q5_K, 2304, "Q5_K/2304"},
    };
    for (size_t i = 0; i < sizeof shapes / sizeof shapes[0]; i++) {
        test_quant(&shapes[i]);
    }

    if (nx_test_fast_ok()) {
        float *a = alloc_f32(64), *b = alloc_f32(64);
        for (size_t i = 0; i < 64; i++) {
            a[i] = rnd_f32(1.0f);
            b[i] = rnd_f32(1.0f);
        }
        const float got_avx = nx_dot_f32(a, b, 64);
        nx_set_fast(0);
        const float got_ref = nx_dot_f32(a, b, 64);
        CHECK(fabsf(got_avx - got_ref) <= 1e-5f * (1.0f + fabsf(got_ref)),
              "scalar fallback dispatch %g vs %g", got_avx, got_ref);
        CHECK(nx_has_quant_kernel(NX_TYPE_Q4_K) == 0, "scalar host must not claim a quant kernel");
        nx_set_fast(1);
        CHECK(nx_has_quant_kernel(NX_TYPE_Q4_K) == 1, "fast host must claim a quant kernel");
        free(a);
        free(b);
    }

    {
        static const size_t wht_sizes[] = { 4, 8, 16, 32, 64, 128, 256, 384 };
        for (size_t si = 0; si < sizeof wht_sizes / sizeof wht_sizes[0]; si++) {
            const size_t n = wht_sizes[si];
            float *a = alloc_f32(n), *b = alloc_f32(n);
            for (size_t i = 0; i < n; i++) {
                a[i] = rnd_f32(2.0f);
                b[i] = a[i];
            }
            nx_wht_f32(a, n);
            nx_set_fast(0);
            nx_wht_f32(b, n);
            nx_set_fast(1);
            for (size_t i = 0; i < n; i++) {
                CHECK(fabsf(a[i] - b[i]) <= 1e-5f * (1.0f + fabsf(b[i])),
                      "wht n=%zu i=%zu %g vs %g", n, i, a[i], b[i]);
            }
            nx_wht_f32(a, n);
            nx_set_fast(0);
            nx_wht_f32(b, n);
            nx_set_fast(1);
            for (size_t i = 0; i < n; i++) {
                CHECK(fabsf(a[i] - b[i]) <= 2e-5f * (1.0f + fabsf(b[i])),
                      "wht^2 n=%zu i=%zu", n, i);
            }
            free(a);
            free(b);
        }

        for (int g = 1; g <= 8; g++) {
            static const size_t dims[] = { 37, 128 };
            for (size_t di = 0; di < 2; di++) {
                const size_t dim = dims[di];
                const size_t nk = 16;
                const size_t vstride = dim + 4;
                const size_t sstride = nk + 3;
                float *kf = alloc_f32(dim), *q = alloc_f32((size_t)g * dim);
                int8_t *ki8 = (int8_t *)calloc(nk * vstride, 1);
                uint16_t *vf16 = (uint16_t *)calloc(nk * vstride, 2);
                float *vf32 = alloc_f32(nk * vstride);
                float *vs = alloc_f32(nk);
                float *scores = alloc_f32((size_t)g * sstride);
                float *sc_a = alloc_f32((size_t)g), *sc_b = alloc_f32((size_t)g);
                float *oa = alloc_f32((size_t)g * dim), *ob = alloc_f32((size_t)g * dim);
                for (size_t i = 0; i < dim; i++) kf[i] = rnd_f32(1.0f);
                for (size_t i = 0; i < (size_t)g * dim; i++) q[i] = rnd_f32(1.0f);
                for (size_t k = 0; k < nk; k++) {
                    vs[k] = 0.02f + 0.01f * (float)k;
                    for (size_t i = 0; i < dim; i++) {
                        float val = rnd_f32(1.0f);
                        vf32[k * vstride + i] = val;
                        vf16[k * vstride + i] = nx_fp32_to_fp16(val);
                        ki8[k * vstride + i] = (int8_t)((int)(rng_next() % 255) - 127);
                    }
                    for (int h = 0; h < g; h++) {
                        scores[(size_t)h * sstride + k] = rnd_f32(0.5f);
                    }
                }
                nx_dot_f32_group(kf, q, dim, sc_a, g);
                nx_set_fast(0);
                nx_dot_f32_group(kf, q, dim, sc_b, g);
                nx_set_fast(1);
                for (int h = 0; h < g; h++) {
                    CHECK(fabsf(sc_a[h] - sc_b[h]) <= 1e-4f * (1.0f + fabsf(sc_b[h])),
                          "dot_f32_group g=%d dim=%zu h=%d", g, dim, h);
                }
                nx_dot_i8_group(ki8, 0.03f, q, dim, sc_a, g);
                nx_set_fast(0);
                nx_dot_i8_group(ki8, 0.03f, q, dim, sc_b, g);
                nx_set_fast(1);
                for (int h = 0; h < g; h++) {
                    CHECK(fabsf(sc_a[h] - sc_b[h]) <= 1e-3f * (1.0f + fabsf(sc_b[h])),
                          "dot_i8_group g=%d dim=%zu h=%d", g, dim, h);
                }
                nx_axpy_f16_group_block(vf16, vstride, scores, sstride, nk, oa, dim, g);
                nx_set_fast(0);
                nx_axpy_f16_group_block(vf16, vstride, scores, sstride, nk, ob, dim, g);
                nx_set_fast(1);
                for (size_t i = 0; i < (size_t)g * dim; i++) {
                    CHECK(fabsf(oa[i] - ob[i]) <= 1e-3f * (1.0f + fabsf(ob[i])),
                          "axpy_f16_block g=%d dim=%zu i=%zu", g, dim, i);
                }
                memset(oa, 0, (size_t)g * dim * sizeof(float));
                memset(ob, 0, (size_t)g * dim * sizeof(float));
                nx_axpy_i8_group_block(ki8, vstride, vs, 1, scores, sstride, nk, oa, dim, g);
                nx_set_fast(0);
                nx_axpy_i8_group_block(ki8, vstride, vs, 1, scores, sstride, nk, ob, dim, g);
                nx_set_fast(1);
                for (size_t i = 0; i < (size_t)g * dim; i++) {
                    CHECK(fabsf(oa[i] - ob[i]) <= 1e-3f * (1.0f + fabsf(ob[i])),
                          "axpy_i8_block g=%d dim=%zu i=%zu", g, dim, i);
                }
                memset(oa, 0, (size_t)g * dim * sizeof(float));
                memset(ob, 0, (size_t)g * dim * sizeof(float));
                nx_axpy_f32_group_block(vf32, vstride, scores, sstride, nk, oa, dim, g);
                nx_set_fast(0);
                nx_axpy_f32_group_block(vf32, vstride, scores, sstride, nk, ob, dim, g);
                nx_set_fast(1);
                for (size_t i = 0; i < (size_t)g * dim; i++) {
                    CHECK(fabsf(oa[i] - ob[i]) <= 1e-4f * (1.0f + fabsf(ob[i])),
                          "axpy_f32_block g=%d dim=%zu i=%zu", g, dim, i);
                }
                free(kf); free(q); free(ki8); free(vf16); free(vf32);
                free(vs); free(scores); free(sc_a); free(sc_b); free(oa); free(ob);
            }
        }

        {
            const size_t n = 2573;
            float *d0 = alloc_f32(n), *d1 = alloc_f32(n);
            float *s0 = alloc_f32(n), *s1 = alloc_f32(n), *s2 = alloc_f32(n), *s3 = alloc_f32(n);
            for (size_t i = 0; i < n; i++) {
                d0[i] = d1[i] = rnd_f32(1.0f);
                s0[i] = rnd_f32(1.0f);
                s1[i] = rnd_f32(1.0f);
                s2[i] = rnd_f32(1.0f);
                s3[i] = rnd_f32(1.0f);
            }
            nx_moe_combine4_f32(d0, s0, 0.4f, s1, 0.3f, s2, 0.2f, s3, 0.1f, n);
            nx_set_fast(0);
            nx_moe_combine4_f32(d1, s0, 0.4f, s1, 0.3f, s2, 0.2f, s3, 0.1f, n);
            nx_set_fast(1);
            for (size_t i = 0; i < n; i++) {
                CHECK(fabsf(d0[i] - d1[i]) <= 1e-5f * (1.0f + fabsf(d1[i])),
                      "moe_combine4 i=%zu", i);
            }
            s0[137] = 99.0f;
            s0[512] = 99.0f;
            const size_t ia = nx_argmax_f32(s0, n);
            nx_set_fast(0);
            const size_t ib = nx_argmax_f32(s0, n);
            nx_set_fast(1);
            CHECK(ia == 137 && ib == 137, "argmax tie got %zu vs %zu", ia, ib);
            free(d0); free(d1); free(s0); free(s1); free(s2); free(s3);
        }

        {
            const size_t nat = 2338, pad = 2368;
            float *src = alloc_f32(nat);
            for (size_t i = 0; i < nat; i++) src[i] = rnd_f32(2.0f);
            nx_block_q8_0_act *ba = (nx_block_q8_0_act *)calloc(pad / 32, sizeof(nx_block_q8_0_act));
            nx_block_q8_0_act *bb = (nx_block_q8_0_act *)calloc(pad / 32, sizeof(nx_block_q8_0_act));
            nx_quantize_q8_0_padded(src, nat, pad, ba);
            nx_set_fast(0);
            nx_quantize_q8_0_padded(src, nat, pad, bb);
            nx_set_fast(1);
            for (size_t b = 0; b < pad / 32; b++) {
                CHECK(fabsf(ba[b].d - bb[b].d) <= 1e-6f * (1.0f + fabsf(bb[b].d)), "q8_0 pad d");
                CHECK(fabsf(ba[b].d_sum8 - bb[b].d_sum8) <= 1e-4f * (1.0f + fabsf(bb[b].d_sum8)),
                      "q8_0 pad d_sum8");
                for (size_t i = 0; i < 32; i++) {
                    CHECK(abs((int)ba[b].qs[i] - (int)bb[b].qs[i]) <= 1, "q8_0 pad qs");
                }
            }
            free(src); free(ba); free(bb);
        }
    }

    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
        const struct {
            int type;
            size_t cols;
            size_t rows;
            const char *name;
        } bench[] = {
            {NX_TYPE_Q4_0, 2560, 4096, "Q4_0 2560x4096"},
            {NX_TYPE_Q4_K, 2560, 4096, "Q4_K 2560x4096"},
            {NX_TYPE_Q5_K, 2560, 4096, "Q5_K 2560x4096"},
            {NX_TYPE_Q8_0, 2560, 4096, "Q8_0 2560x4096"},
        };
        for (size_t i = 0; i < sizeof bench / sizeof bench[0]; i++) {
            double gbs = 0.0, gmacs = 0.0;
            bench_quant(bench[i].type, bench[i].cols, bench[i].rows, &gbs, &gmacs);
            printf("bench %-18s %6.2f GB/s %6.2f GMAC/s\n", bench[i].name, gbs, gmacs);
        }
        for (size_t i = 0; i < sizeof bench / sizeof bench[0]; i++) {
            double gbs = 0.0, gmacs = 0.0;
            bench_many(bench[i].type, bench[i].cols, 512, 8, &gbs, &gmacs);
            printf("bench %-18s %6.2f GB/s %6.2f GMAC/s (8 tokens/tile f32)\n", bench[i].name,
                   gbs, gmacs);
        }
        for (size_t i = 0; i < sizeof bench / sizeof bench[0]; i++) {
            const int type = bench[i].type;
            const size_t cols = bench[i].cols;
            const size_t rows = bench[i].rows;
            const size_t block = (size_t)nx_type_block(type);
            const size_t row_bytes = nx_type_size(type) * (cols / block);
            const int is_k = (type == NX_TYPE_Q4_K || type == NX_TYPE_Q5_K);
            const size_t x_stride = is_k ? (cols / NX_QK_K) * sizeof(nx_block_q8_k_act)
                                         : (cols / NX_QK4_0) * sizeof(nx_block_q8_0_act);
            uint8_t *raw = (uint8_t *)malloc(row_bytes * rows);
            fill_blocks(type, raw, cols);
            float *x = alloc_f32(cols * 10);
            for (size_t j = 0; j < cols * 10; j++) x[j] = rnd_f32(1.0f);
            uint8_t *xq = (uint8_t *)calloc(10, x_stride);
            for (size_t t = 0; t < 10; t++) {
                if (is_k) {
                    nx_quantize_q8_k(x + t * cols, (nx_block_q8_k_act *)(xq + t * x_stride), cols);
                } else {
                    nx_quantize_q8_0_padded(x + t * cols, cols, cols,
                                            (nx_block_q8_0_act *)(xq + t * x_stride));
                }
            }
            float *y = alloc_f32(rows * 10);
            nx_quant_rows_q8(type, raw, row_bytes, xq, rows, cols, y, NULL, false);
            double best1 = 1e9;
            for (int r = 0; r < 3; r++) {
                double t0 = now_s();
                nx_quant_rows_q8(type, raw, row_bytes, xq, rows, cols, y, NULL, false);
                double dt = now_s() - t0;
                if (dt < best1) best1 = dt;
            }
            printf("bench Q8-1t %-12s %6.2f GB/s %6.2f GMAC/s\n", bench[i].name,
                   (double)(row_bytes * rows) / best1 / 1e9,
                   (double)(rows * cols) / best1 / 1e9);

            const size_t p_rows = 1024;
            nx_quant_gemm_q8(type, raw, row_bytes, xq, x_stride, 2, p_rows, cols, y, p_rows, NULL, false);
            double best2 = 1e9;
            for (int r = 0; r < 3; r++) {
                double t0 = now_s();
                nx_quant_gemm_q8(type, raw, row_bytes, xq, x_stride, 2, p_rows, cols, y, p_rows, NULL, false);
                double dt = now_s() - t0;
                if (dt < best2) best2 = dt;
            }
            printf("bench Q8-2t %-12s %6.2f GB/s %6.2f GMAC/s (2 tokens)\n", bench[i].name,
                   (double)(row_bytes * p_rows) / best2 / 1e9,
                   (double)(p_rows * cols * 2) / best2 / 1e9);

            const size_t nt = is_k ? 10 : 8;
            nx_quant_gemm_q8(type, raw, row_bytes, xq, x_stride, nt, p_rows, cols, y, p_rows, NULL, false);
            double bestn = 1e9;
            for (int r = 0; r < 3; r++) {
                double t0 = now_s();
                nx_quant_gemm_q8(type, raw, row_bytes, xq, x_stride, nt, p_rows, cols, y, p_rows, NULL, false);
                double dt = now_s() - t0;
                if (dt < bestn) bestn = dt;
            }
            printf("bench Q8-%zut %-11s %6.2f GB/s %6.2f GMAC/s (%zu tokens)\n", nt, bench[i].name,
                   (double)(row_bytes * p_rows) / bestn / 1e9,
                   (double)(p_rows * cols * nt) / bestn / 1e9, nt);
            free(raw); free(x); free(xq); free(y);
        }
    }

    printf("%d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
