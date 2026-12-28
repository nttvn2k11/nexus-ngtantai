#include <string.h>

#include <immintrin.h>

#include "nx_internal.h"

#if defined(__clang__) || defined(__GNUC__)
#define NX_TARGET_AVX2 __attribute__((target("avx2,fma,f16c")))
#elif defined(_MSC_VER)
#define NX_TARGET_AVX2
#else
#define NX_TARGET_AVX2
#endif

NX_TARGET_AVX2 static inline uint16_t nx_load_u16(const void *p)
{
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

NX_TARGET_AVX2 static inline float nx_hsum_ps(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    __m128 sh2 = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh2);
    return _mm_cvtss_f32(s);
}

NX_TARGET_AVX2 static inline float nx_hsum4(__m128 v)
{
    __m128 sh = _mm_movehdup_ps(v);
    __m128 s = _mm_add_ps(v, sh);
    __m128 sh2 = _mm_movehl_ps(sh, s);
    return _mm_cvtss_f32(_mm_add_ss(s, sh2));
}

NX_TARGET_AVX2 static inline __m256 nx_cvt8u(__m128i v)
{
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v));
}

NX_TARGET_AVX2 static inline __m256 nx_cvt8i(__m128i v)
{
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
}

NX_TARGET_AVX2 static inline void nx_get_scale_min_k4(size_t j, const uint8_t *q, uint8_t *sc, uint8_t *m)
{
    if (j < 4) {
        *sc = (uint8_t)(q[j] & 63);
        *m = (uint8_t)(q[j + 4] & 63);
    } else {
        uint8_t d = (uint8_t)((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        uint8_t mm = (uint8_t)(((q[j + 4] >> 4) & 0x0F) | ((q[j] >> 6) << 4));
        *sc = d;
        *m = mm;
    }
}

NX_TARGET_AVX2 static float nx_dot_q4_0_avx(const unsigned char *NX_RESTRICT src, const float *NX_RESTRICT x, size_t n)
{
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256 v8 = _mm256_set1_ps(8.0f);
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps();
    __m256 a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps();
    __m256 a7 = _mm256_setzero_ps();
    size_t off = 0;
    const unsigned char *p = src;
    while (off + 64 <= n) {
        _mm_prefetch((const char *)p + 36, _MM_HINT_T0);
        _mm_prefetch((const char *)(x + off + 64), _MM_HINT_T0);
        uint16_t dbits = nx_load_u16(p);
        __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)dbits));
        __m128i qs = _mm_loadu_si128((const __m128i *)(p + 2));
        __m128i lo8 = _mm_and_si128(qs, m4);
        __m128i hi8 = _mm_and_si128(_mm_srli_epi16(qs, 4), m4);
        const float *NX_RESTRICT xb = x + off;
        __m256 q0 = _mm256_mul_ps(_mm256_sub_ps(nx_cvt8u(lo8), v8), dv);
        __m256 q1 = _mm256_mul_ps(_mm256_sub_ps(nx_cvt8u(_mm_srli_si128(lo8, 8)), v8), dv);
        __m256 q2 = _mm256_mul_ps(_mm256_sub_ps(nx_cvt8u(hi8), v8), dv);
        __m256 q3 = _mm256_mul_ps(_mm256_sub_ps(nx_cvt8u(_mm_srli_si128(hi8, 8)), v8), dv);
        a0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(xb), a0);
        a1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xb + 8), a1);
        a2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb + 16), a2);
        a3 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb + 24), a3);
        const unsigned char *p1 = p + 18;
        uint16_t dbits1 = nx_load_u16(p1);
        __m256 dv1 = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)dbits1));
        __m128i qs1 = _mm_loadu_si128((const __m128i *)(p1 + 2));
        __m128i lo8_1 = _mm_and_si128(qs1, m4);
        __m128i hi8_1 = _mm_and_si128(_mm_srli_epi16(qs1, 4), m4);
        const float *NX_RESTRICT xb1 = xb + 32;
        __m256 q0_1 = _mm256_mul_ps(_mm256_sub_ps(nx_cvt8u(lo8_1), v8), dv1);
        __m256 q1_1 = _mm256_mul_ps(_mm256_sub_ps(nx_cvt8u(_mm_srli_si128(lo8_1, 8)), v8), dv1);
        __m256 q2_1 = _mm256_mul_ps(_mm256_sub_ps(nx_cvt8u(hi8_1), v8), dv1);
        __m256 q3_1 = _mm256_mul_ps(_mm256_sub_ps(nx_cvt8u(_mm_srli_si128(hi8_1, 8)), v8), dv1);
        a4 = _mm256_fmadd_ps(q0_1, _mm256_loadu_ps(xb1), a4);
        a5 = _mm256_fmadd_ps(q1_1, _mm256_loadu_ps(xb1 + 8), a5);
        a6 = _mm256_fmadd_ps(q2_1, _mm256_loadu_ps(xb1 + 16), a6);
        a7 = _mm256_fmadd_ps(q3_1, _mm256_loadu_ps(xb1 + 24), a7);
        off += 64;
        p += 36;
    }
    while (off < n) {
        uint16_t dbits = nx_load_u16(p);
        __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)dbits));
        __m128i qs = _mm_loadu_si128((const __m128i *)(p + 2));
        __m128i lo8 = _mm_and_si128(qs, m4);
        __m128i hi8 = _mm_and_si128(_mm_srli_epi16(qs, 4), m4);
        const float *NX_RESTRICT xb = x + off;
        __m256 q0 = _mm256_mul_ps(_mm256_sub_ps(nx_cvt8u(lo8), v8), dv);
        __m256 q1 = _mm256_mul_ps(_mm256_sub_ps(nx_cvt8u(_mm_srli_si128(lo8, 8)), v8), dv);
        __m256 q2 = _mm256_mul_ps(_mm256_sub_ps(nx_cvt8u(hi8), v8), dv);
        __m256 q3 = _mm256_mul_ps(_mm256_sub_ps(nx_cvt8u(_mm_srli_si128(hi8, 8)), v8), dv);
        a0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(xb), a0);
        a1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xb + 8), a1);
        a2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb + 16), a2);
        a3 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb + 24), a3);
        off += 32;
        p += 18;
    }
    {
        __m256 acc = _mm256_add_ps(
            _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)),
            _mm256_add_ps(_mm256_add_ps(a4, a5), _mm256_add_ps(a6, a7)));
        return nx_hsum_ps(acc);
    }
}

NX_TARGET_AVX2 static float nx_dot_q8_0_avx(const unsigned char *NX_RESTRICT src, const float *NX_RESTRICT x, size_t n)
{
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps();
    __m256 a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps();
    __m256 a7 = _mm256_setzero_ps();
    size_t off = 0;
    const unsigned char *p = src;
    while (off + 64 <= n) {
        _mm_prefetch((const char *)p + 68, _MM_HINT_T0);
        _mm_prefetch((const char *)(x + off + 64), _MM_HINT_T0);
        uint16_t dbits = nx_load_u16(p);
        __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)dbits));
        __m128i aa = _mm_loadu_si128((const __m128i *)(p + 2));
        __m128i bb = _mm_loadu_si128((const __m128i *)(p + 18));
        __m256 q0 = _mm256_mul_ps(nx_cvt8i(aa), dv);
        __m256 q1 = _mm256_mul_ps(nx_cvt8i(_mm_srli_si128(aa, 8)), dv);
        __m256 q2 = _mm256_mul_ps(nx_cvt8i(bb), dv);
        __m256 q3 = _mm256_mul_ps(nx_cvt8i(_mm_srli_si128(bb, 8)), dv);
        const float *NX_RESTRICT xb = x + off;
        a0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(xb), a0);
        a1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xb + 8), a1);
        a2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb + 16), a2);
        a3 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb + 24), a3);
        const unsigned char *p1 = p + 34;
        uint16_t dbits1 = nx_load_u16(p1);
        __m256 dv1 = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)dbits1));
        __m128i aa1 = _mm_loadu_si128((const __m128i *)(p1 + 2));
        __m128i bb1 = _mm_loadu_si128((const __m128i *)(p1 + 18));
        __m256 q0_1 = _mm256_mul_ps(nx_cvt8i(aa1), dv1);
        __m256 q1_1 = _mm256_mul_ps(nx_cvt8i(_mm_srli_si128(aa1, 8)), dv1);
        __m256 q2_1 = _mm256_mul_ps(nx_cvt8i(bb1), dv1);
        __m256 q3_1 = _mm256_mul_ps(nx_cvt8i(_mm_srli_si128(bb1, 8)), dv1);
        const float *NX_RESTRICT xb1 = xb + 32;
        a4 = _mm256_fmadd_ps(q0_1, _mm256_loadu_ps(xb1), a4);
        a5 = _mm256_fmadd_ps(q1_1, _mm256_loadu_ps(xb1 + 8), a5);
        a6 = _mm256_fmadd_ps(q2_1, _mm256_loadu_ps(xb1 + 16), a6);
        a7 = _mm256_fmadd_ps(q3_1, _mm256_loadu_ps(xb1 + 24), a7);
        off += 64;
        p += 68;
    }
    while (off < n) {
        uint16_t dbits = nx_load_u16(p);
        __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)dbits));
        __m128i aa = _mm_loadu_si128((const __m128i *)(p + 2));
        __m128i bb = _mm_loadu_si128((const __m128i *)(p + 18));
        __m256 q0 = _mm256_mul_ps(nx_cvt8i(aa), dv);
        __m256 q1 = _mm256_mul_ps(nx_cvt8i(_mm_srli_si128(aa, 8)), dv);
        __m256 q2 = _mm256_mul_ps(nx_cvt8i(bb), dv);
        __m256 q3 = _mm256_mul_ps(nx_cvt8i(_mm_srli_si128(bb, 8)), dv);
        const float *NX_RESTRICT xb = x + off;
        a0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(xb), a0);
        a1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xb + 8), a1);
        a2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb + 16), a2);
        a3 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb + 24), a3);
        off += 32;
        p += 34;
    }
    {
        __m256 acc = _mm256_add_ps(
            _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)),
            _mm256_add_ps(_mm256_add_ps(a4, a5), _mm256_add_ps(a6, a7)));
        return nx_hsum_ps(acc);
    }
}

NX_TARGET_AVX2 static float nx_dot_q4_k_avx(const unsigned char *NX_RESTRICT src, const float *NX_RESTRICT x, size_t n)
{
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps();
    __m256 a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps();
    __m256 a7 = _mm256_setzero_ps();
    size_t off = 0;
    const unsigned char *p = src;
    while (off < n) {
        _mm_prefetch((const char *)p + 144, _MM_HINT_T0);
        _mm_prefetch((const char *)(x + off + 256), _MM_HINT_T0);
        __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p)));
        __m256 dmv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p + 2)));
        const unsigned char *scales = p + 4;
        const unsigned char *qs = p + 16;
        size_t j;
        for (j = 0; j < 4; j++) {
            uint8_t sc, mm;
            nx_get_scale_min_k4(j, scales, &sc, &mm);
            __m256 dl = _mm256_mul_ps(dv, _mm256_set1_ps((float)sc));
            __m256 ml = _mm256_mul_ps(dmv, _mm256_set1_ps((float)mm));
            const unsigned char *qptr = qs + 32 * (j / 2);
            __m256i qb = _mm256_loadu_si256((const __m256i *)qptr);
            __m256i nib = ((j & 1) == 0) ? _mm256_and_si256(qb, m4)
                                         : _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);
            __m128i nlo = _mm256_castsi256_si128(nib);
            __m128i nhi = _mm256_extracti128_si256(nib, 1);
            const float *NX_RESTRICT xb = x + off + j * 32;
            __m256 x0 = _mm256_loadu_ps(xb);
            __m256 x1 = _mm256_loadu_ps(xb + 8);
            __m256 x2 = _mm256_loadu_ps(xb + 16);
            __m256 x3 = _mm256_loadu_ps(xb + 24);
            __m256 v0 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(nlo)), ml);
            __m256 v1 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(_mm_srli_si128(nlo, 8))), ml);
            __m256 v2 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(nhi)), ml);
            __m256 v3 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(_mm_srli_si128(nhi, 8))), ml);
            a0 = _mm256_fmadd_ps(v0, x0, a0);
            a1 = _mm256_fmadd_ps(v1, x1, a1);
            a2 = _mm256_fmadd_ps(v2, x2, a2);
            a3 = _mm256_fmadd_ps(v3, x3, a3);
        }
        for (j = 4; j < 8; j++) {
            uint8_t sc, mm;
            nx_get_scale_min_k4(j, scales, &sc, &mm);
            __m256 dl = _mm256_mul_ps(dv, _mm256_set1_ps((float)sc));
            __m256 ml = _mm256_mul_ps(dmv, _mm256_set1_ps((float)mm));
            const unsigned char *qptr = qs + 32 * (j / 2);
            __m256i qb = _mm256_loadu_si256((const __m256i *)qptr);
            __m256i nib = ((j & 1) == 0) ? _mm256_and_si256(qb, m4)
                                         : _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);
            __m128i nlo = _mm256_castsi256_si128(nib);
            __m128i nhi = _mm256_extracti128_si256(nib, 1);
            const float *NX_RESTRICT xb = x + off + j * 32;
            __m256 x0 = _mm256_loadu_ps(xb);
            __m256 x1 = _mm256_loadu_ps(xb + 8);
            __m256 x2 = _mm256_loadu_ps(xb + 16);
            __m256 x3 = _mm256_loadu_ps(xb + 24);
            __m256 v0 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(nlo)), ml);
            __m256 v1 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(_mm_srli_si128(nlo, 8))), ml);
            __m256 v2 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(nhi)), ml);
            __m256 v3 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(_mm_srli_si128(nhi, 8))), ml);
            a4 = _mm256_fmadd_ps(v0, x0, a4);
            a5 = _mm256_fmadd_ps(v1, x1, a5);
            a6 = _mm256_fmadd_ps(v2, x2, a6);
            a7 = _mm256_fmadd_ps(v3, x3, a7);
        }
        off += 256;
        p += 144;
    }
    {
        __m256 acc = _mm256_add_ps(
            _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)),
            _mm256_add_ps(_mm256_add_ps(a4, a5), _mm256_add_ps(a6, a7)));
        return nx_hsum_ps(acc);
    }
}

NX_TARGET_AVX2 static float nx_dot_q5_k_avx(const unsigned char *NX_RESTRICT src, const float *NX_RESTRICT x, size_t n)
{
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(0x0101);
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    size_t off = 0;
    const unsigned char *p = src;
    while (off < n) {
        _mm_prefetch((const char *)p + 176, _MM_HINT_T0);
        _mm_prefetch((const char *)(x + off + 256), _MM_HINT_T0);
        __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p)));
        __m256 dmv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p + 2)));
        const unsigned char *scales = p + 4;
        const unsigned char *qh = p + 16;
        const unsigned char *qs = p + 48;
        __m256i qhb = _mm256_loadu_si256((const __m256i *)qh);
        size_t j;
        for (j = 0; j < 8; j++) {
            uint8_t sc, mm;
            nx_get_scale_min_k4(j, scales, &sc, &mm);
            __m256 dl = _mm256_mul_ps(dv, _mm256_set1_ps((float)sc));
            __m256 ml = _mm256_mul_ps(dmv, _mm256_set1_ps((float)mm));
            const unsigned char *qptr = qs + 32 * (j / 2);
            __m256i qb = _mm256_loadu_si256((const __m256i *)qptr);
            __m256i lo = ((j & 1) == 0) ? _mm256_and_si256(qb, m4)
                                       : _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);
            __m256i shifted;
            switch (j) {
            case 0: shifted = qhb; break;
            case 1: shifted = _mm256_srli_epi16(qhb, 1); break;
            case 2: shifted = _mm256_srli_epi16(qhb, 2); break;
            case 3: shifted = _mm256_srli_epi16(qhb, 3); break;
            case 4: shifted = _mm256_srli_epi16(qhb, 4); break;
            case 5: shifted = _mm256_srli_epi16(qhb, 5); break;
            case 6: shifted = _mm256_srli_epi16(qhb, 6); break;
            default: shifted = _mm256_srli_epi16(qhb, 7); break;
            }
            __m256i bit = _mm256_and_si256(shifted, ones);
            __m256i val = _mm256_or_si256(lo, _mm256_slli_epi16(bit, 4));
            __m128i vlo = _mm256_castsi256_si128(val);
            __m128i vhi = _mm256_extracti128_si256(val, 1);
            const float *NX_RESTRICT xb = x + off + j * 32;
            __m256 x0 = _mm256_loadu_ps(xb);
            __m256 x1 = _mm256_loadu_ps(xb + 8);
            __m256 x2 = _mm256_loadu_ps(xb + 16);
            __m256 x3 = _mm256_loadu_ps(xb + 24);
            __m256 v0 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(vlo)), ml);
            __m256 v1 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(_mm_srli_si128(vlo, 8))), ml);
            __m256 v2 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(vhi)), ml);
            __m256 v3 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(_mm_srli_si128(vhi, 8))), ml);
            a0 = _mm256_fmadd_ps(v0, x0, a0);
            a1 = _mm256_fmadd_ps(v1, x1, a1);
            a2 = _mm256_fmadd_ps(v2, x2, a2);
            a3 = _mm256_fmadd_ps(v3, x3, a3);
        }
        off += 256;
        p += 176;
    }
    {
        __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        return nx_hsum_ps(acc);
    }
}

#define NX_Q4_0_MANY(NT)                                                                                                        \
    NX_TARGET_AVX2 static void nx_q4_0_many_##NT(const unsigned char *NX_RESTRICT src, const float *NX_RESTRICT x, size_t cols, \
                             float *NX_RESTRICT y, size_t y_stride, size_t t0)                                                  \
    {                                                                                                                           \
        const __m128i m4 = _mm_set1_epi8(0x0F);                                                                                 \
        const __m256 v8 = _mm256_set1_ps(8.0f);                                                                                 \
        __m256 acc[NT];                                                                                                         \
        size_t ti;                                                                                                              \
        for (ti = 0; ti < (NT); ti++) acc[ti] = _mm256_setzero_ps();                                                            \
        size_t off = 0;                                                                                                         \
        const unsigned char *p = src;                                                                                           \
        while (off < cols) {                                                                                                    \
            __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p)));                                               \
            __m128i qs = _mm_loadu_si128((const __m128i *)(p + 2));                                                             \
            __m128i lo8 = _mm_and_si128(qs, m4);                                                                                \
            __m128i hi8 = _mm_and_si128(_mm_srli_epi16(qs, 4), m4);                                                             \
            __m256 q0 = _mm256_mul_ps(_mm256_sub_ps(nx_cvt8u(lo8), v8), dv);                                                    \
            __m256 q1 = _mm256_mul_ps(_mm256_sub_ps(nx_cvt8u(_mm_srli_si128(lo8, 8)), v8), dv);                                 \
            __m256 q2 = _mm256_mul_ps(_mm256_sub_ps(nx_cvt8u(hi8), v8), dv);                                                    \
            __m256 q3 = _mm256_mul_ps(_mm256_sub_ps(nx_cvt8u(_mm_srli_si128(hi8, 8)), v8), dv);                                 \
            for (ti = 0; ti < (NT); ti++) {                                                                                     \
                const float *NX_RESTRICT xb = x + (t0 + ti) * cols + off;                                                       \
                acc[ti] = _mm256_fmadd_ps(q0, _mm256_loadu_ps(xb), acc[ti]);                                                    \
                acc[ti] = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xb + 8), acc[ti]);                                                \
                acc[ti] = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb + 16), acc[ti]);                                               \
                acc[ti] = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb + 24), acc[ti]);                                               \
            }                                                                                                                   \
            off += 32;                                                                                                          \
            p += 18;                                                                                                            \
        }                                                                                                                       \
        for (ti = 0; ti < (NT); ti++) {                                                                                         \
            y[(t0 + ti) * y_stride] = nx_hsum_ps(acc[ti]);                                                                      \
        }                                                                                                                       \
    }

NX_Q4_0_MANY(1)
NX_Q4_0_MANY(2)
NX_Q4_0_MANY(3)
NX_Q4_0_MANY(4)
NX_Q4_0_MANY(5)
NX_Q4_0_MANY(6)
NX_Q4_0_MANY(7)
NX_Q4_0_MANY(8)

NX_TARGET_AVX2 static void nx_q4_0_many(const unsigned char *NX_RESTRICT src, const float *NX_RESTRICT x, size_t cols,
                         float *NX_RESTRICT y, size_t y_stride, size_t t0, size_t nt)
{
    size_t done = 0;
    while (nt - done > 8) {
        nx_q4_0_many_8(src, x, cols, y, y_stride, t0 + done);
        done += 8;
    }
    switch (nt - done) {
    case 8: nx_q4_0_many_8(src, x, cols, y, y_stride, t0 + done); break;
    case 7: nx_q4_0_many_7(src, x, cols, y, y_stride, t0 + done); break;
    case 6: nx_q4_0_many_6(src, x, cols, y, y_stride, t0 + done); break;
    case 5: nx_q4_0_many_5(src, x, cols, y, y_stride, t0 + done); break;
    case 4: nx_q4_0_many_4(src, x, cols, y, y_stride, t0 + done); break;
    case 3: nx_q4_0_many_3(src, x, cols, y, y_stride, t0 + done); break;
    case 2: nx_q4_0_many_2(src, x, cols, y, y_stride, t0 + done); break;
    case 1: nx_q4_0_many_1(src, x, cols, y, y_stride, t0 + done); break;
    case 0: break;
    default: break;
    }
}

#define NX_Q8_0_MANY(NT)                                                                                                        \
    NX_TARGET_AVX2 static void nx_q8_0_many_##NT(const unsigned char *NX_RESTRICT src, const float *NX_RESTRICT x, size_t cols, \
                             float *NX_RESTRICT y, size_t y_stride, size_t t0)                                                  \
    {                                                                                                                           \
        __m256 acc[NT];                                                                                                         \
        size_t ti;                                                                                                              \
        for (ti = 0; ti < (NT); ti++) acc[ti] = _mm256_setzero_ps();                                                            \
        size_t off = 0;                                                                                                         \
        const unsigned char *p = src;                                                                                           \
        while (off < cols) {                                                                                                    \
            __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p)));                                               \
            __m128i a = _mm_loadu_si128((const __m128i *)(p + 2));                                                              \
            __m128i b = _mm_loadu_si128((const __m128i *)(p + 18));                                                             \
            __m256 q0 = _mm256_mul_ps(nx_cvt8i(a), dv);                                                                         \
            __m256 q1 = _mm256_mul_ps(nx_cvt8i(_mm_srli_si128(a, 8)), dv);                                                      \
            __m256 q2 = _mm256_mul_ps(nx_cvt8i(b), dv);                                                                         \
            __m256 q3 = _mm256_mul_ps(nx_cvt8i(_mm_srli_si128(b, 8)), dv);                                                      \
            for (ti = 0; ti < (NT); ti++) {                                                                                     \
                const float *NX_RESTRICT xb = x + (t0 + ti) * cols + off;                                                       \
                acc[ti] = _mm256_fmadd_ps(q0, _mm256_loadu_ps(xb), acc[ti]);                                                    \
                acc[ti] = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xb + 8), acc[ti]);                                                \
                acc[ti] = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb + 16), acc[ti]);                                               \
                acc[ti] = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb + 24), acc[ti]);                                               \
            }                                                                                                                   \
            off += 32;                                                                                                          \
            p += 34;                                                                                                            \
        }                                                                                                                       \
        for (ti = 0; ti < (NT); ti++) {                                                                                         \
            y[(t0 + ti) * y_stride] = nx_hsum_ps(acc[ti]);                                                                      \
        }                                                                                                                       \
    }

NX_Q8_0_MANY(1)
NX_Q8_0_MANY(2)
NX_Q8_0_MANY(3)
NX_Q8_0_MANY(4)
NX_Q8_0_MANY(5)
NX_Q8_0_MANY(6)
NX_Q8_0_MANY(7)
NX_Q8_0_MANY(8)

NX_TARGET_AVX2 static void nx_q8_0_many(const unsigned char *NX_RESTRICT src, const float *NX_RESTRICT x, size_t cols,
                         float *NX_RESTRICT y, size_t y_stride, size_t t0, size_t nt)
{
    size_t done = 0;
    while (nt - done > 8) {
        nx_q8_0_many_8(src, x, cols, y, y_stride, t0 + done);
        done += 8;
    }
    switch (nt - done) {
    case 8: nx_q8_0_many_8(src, x, cols, y, y_stride, t0 + done); break;
    case 7: nx_q8_0_many_7(src, x, cols, y, y_stride, t0 + done); break;
    case 6: nx_q8_0_many_6(src, x, cols, y, y_stride, t0 + done); break;
    case 5: nx_q8_0_many_5(src, x, cols, y, y_stride, t0 + done); break;
    case 4: nx_q8_0_many_4(src, x, cols, y, y_stride, t0 + done); break;
    case 3: nx_q8_0_many_3(src, x, cols, y, y_stride, t0 + done); break;
    case 2: nx_q8_0_many_2(src, x, cols, y, y_stride, t0 + done); break;
    case 1: nx_q8_0_many_1(src, x, cols, y, y_stride, t0 + done); break;
    case 0: break;
    default: break;
    }
}

#define NX_Q4_K_MANY(NT)                                                                                                        \
    NX_TARGET_AVX2 static void nx_q4_k_many_##NT(const unsigned char *NX_RESTRICT src, const float *NX_RESTRICT x, size_t cols, \
                             float *NX_RESTRICT y, size_t y_stride, size_t t0)                                                  \
    {                                                                                                                           \
        const __m256i m4 = _mm256_set1_epi8(0x0F);                                                                              \
        __m256 acc[NT];                                                                                                         \
        size_t ti;                                                                                                              \
        for (ti = 0; ti < (NT); ti++) acc[ti] = _mm256_setzero_ps();                                                            \
        size_t off = 0;                                                                                                         \
        const unsigned char *p = src;                                                                                           \
        while (off < cols) {                                                                                                    \
            __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p)));                                               \
            __m256 dmv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p + 2)));                                          \
            const unsigned char *scales = p + 4;                                                                                \
            const unsigned char *qs = p + 16;                                                                                   \
            size_t j;                                                                                                           \
            for (j = 0; j < 8; j++) {                                                                                           \
                uint8_t sc, mm;                                                                                                 \
                nx_get_scale_min_k4(j, scales, &sc, &mm);                                                                       \
                __m256 dl = _mm256_mul_ps(dv, _mm256_set1_ps((float)sc));                                                       \
                __m256 ml = _mm256_mul_ps(dmv, _mm256_set1_ps((float)mm));                                                      \
                const unsigned char *qptr = qs + 32 * (j / 2);                                                                  \
                __m256i qb = _mm256_loadu_si256((const __m256i *)qptr);                                                         \
                __m256i nib = ((j & 1) == 0) ? _mm256_and_si256(qb, m4)                                                         \
                                             : _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);                                  \
                __m128i nlo = _mm256_castsi256_si128(nib);                                                                      \
                __m128i nhi = _mm256_extracti128_si256(nib, 1);                                                                 \
                __m256 v0 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(nlo)), ml);                                                \
                __m256 v1 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(_mm_srli_si128(nlo, 8))), ml);                             \
                __m256 v2 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(nhi)), ml);                                                \
                __m256 v3 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(_mm_srli_si128(nhi, 8))), ml);                             \
                for (ti = 0; ti < (NT); ti++) {                                                                                 \
                    const float *NX_RESTRICT xb = x + (t0 + ti) * cols + off + j * 32;                                          \
                    acc[ti] = _mm256_fmadd_ps(v0, _mm256_loadu_ps(xb), acc[ti]);                                                \
                    acc[ti] = _mm256_fmadd_ps(v1, _mm256_loadu_ps(xb + 8), acc[ti]);                                            \
                    acc[ti] = _mm256_fmadd_ps(v2, _mm256_loadu_ps(xb + 16), acc[ti]);                                           \
                    acc[ti] = _mm256_fmadd_ps(v3, _mm256_loadu_ps(xb + 24), acc[ti]);                                           \
                }                                                                                                               \
            }                                                                                                                   \
            off += 256;                                                                                                         \
            p += 144;                                                                                                           \
        }                                                                                                                       \
        for (ti = 0; ti < (NT); ti++) {                                                                                         \
            y[(t0 + ti) * y_stride] = nx_hsum_ps(acc[ti]);                                                                      \
        }                                                                                                                       \
    }

NX_Q4_K_MANY(1)
NX_Q4_K_MANY(2)
NX_Q4_K_MANY(3)
NX_Q4_K_MANY(4)
NX_Q4_K_MANY(5)
NX_Q4_K_MANY(6)
NX_Q4_K_MANY(7)
NX_Q4_K_MANY(8)

NX_TARGET_AVX2 static void nx_q4_k_many(const unsigned char *NX_RESTRICT src, const float *NX_RESTRICT x, size_t cols,
                         float *NX_RESTRICT y, size_t y_stride, size_t t0, size_t nt)
{
    size_t done = 0;
    while (nt - done > 8) {
        nx_q4_k_many_8(src, x, cols, y, y_stride, t0 + done);
        done += 8;
    }
    switch (nt - done) {
    case 8: nx_q4_k_many_8(src, x, cols, y, y_stride, t0 + done); break;
    case 7: nx_q4_k_many_7(src, x, cols, y, y_stride, t0 + done); break;
    case 6: nx_q4_k_many_6(src, x, cols, y, y_stride, t0 + done); break;
    case 5: nx_q4_k_many_5(src, x, cols, y, y_stride, t0 + done); break;
    case 4: nx_q4_k_many_4(src, x, cols, y, y_stride, t0 + done); break;
    case 3: nx_q4_k_many_3(src, x, cols, y, y_stride, t0 + done); break;
    case 2: nx_q4_k_many_2(src, x, cols, y, y_stride, t0 + done); break;
    case 1: nx_q4_k_many_1(src, x, cols, y, y_stride, t0 + done); break;
    case 0: break;
    default: break;
    }
}

#define NX_Q5_K_MANY(NT)                                                                                                        \
    NX_TARGET_AVX2 static void nx_q5_k_many_##NT(const unsigned char *NX_RESTRICT src, const float *NX_RESTRICT x, size_t cols, \
                             float *NX_RESTRICT y, size_t y_stride, size_t t0)                                                  \
    {                                                                                                                           \
        const __m256i m4 = _mm256_set1_epi8(0x0F);                                                                              \
        const __m256i ones = _mm256_set1_epi16(0x0101);                                                                         \
        __m256 acc[NT];                                                                                                         \
        size_t ti;                                                                                                              \
        for (ti = 0; ti < (NT); ti++) acc[ti] = _mm256_setzero_ps();                                                            \
        size_t off = 0;                                                                                                         \
        const unsigned char *p = src;                                                                                           \
        while (off < cols) {                                                                                                    \
            __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p)));                                               \
            __m256 dmv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p + 2)));                                          \
            const unsigned char *scales = p + 4;                                                                                \
            const unsigned char *qh = p + 16;                                                                                   \
            const unsigned char *qs = p + 48;                                                                                   \
            __m256i qhb = _mm256_loadu_si256((const __m256i *)qh);                                                              \
            size_t j;                                                                                                           \
            for (j = 0; j < 8; j++) {                                                                                           \
                uint8_t sc, mm;                                                                                                 \
                nx_get_scale_min_k4(j, scales, &sc, &mm);                                                                       \
                __m256 dl = _mm256_mul_ps(dv, _mm256_set1_ps((float)sc));                                                       \
                __m256 ml = _mm256_mul_ps(dmv, _mm256_set1_ps((float)mm));                                                      \
                const unsigned char *qptr = qs + 32 * (j / 2);                                                                  \
                __m256i qb = _mm256_loadu_si256((const __m256i *)qptr);                                                         \
                __m256i lo = ((j & 1) == 0) ? _mm256_and_si256(qb, m4)                                                          \
                                           : _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);                                    \
                __m256i shifted;                                                                                                \
                switch (j) {                                                                                                    \
                case 0: shifted = qhb; break;                                                                                   \
                case 1: shifted = _mm256_srli_epi16(qhb, 1); break;                                                             \
                case 2: shifted = _mm256_srli_epi16(qhb, 2); break;                                                             \
                case 3: shifted = _mm256_srli_epi16(qhb, 3); break;                                                             \
                case 4: shifted = _mm256_srli_epi16(qhb, 4); break;                                                             \
                case 5: shifted = _mm256_srli_epi16(qhb, 5); break;                                                             \
                case 6: shifted = _mm256_srli_epi16(qhb, 6); break;                                                             \
                default: shifted = _mm256_srli_epi16(qhb, 7); break;                                                            \
                }                                                                                                               \
                __m256i bit = _mm256_and_si256(shifted, ones);                                                                  \
                __m256i val = _mm256_or_si256(lo, _mm256_slli_epi16(bit, 4));                                                   \
                __m128i vlo = _mm256_castsi256_si128(val);                                                                      \
                __m128i vhi = _mm256_extracti128_si256(val, 1);                                                                 \
                __m256 v0 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(vlo)), ml);                                                \
                __m256 v1 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(_mm_srli_si128(vlo, 8))), ml);                             \
                __m256 v2 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(vhi)), ml);                                                \
                __m256 v3 = _mm256_sub_ps(_mm256_mul_ps(dl, nx_cvt8u(_mm_srli_si128(vhi, 8))), ml);                             \
                for (ti = 0; ti < (NT); ti++) {                                                                                 \
                    const float *NX_RESTRICT xb = x + (t0 + ti) * cols + off + j * 32;                                          \
                    acc[ti] = _mm256_fmadd_ps(v0, _mm256_loadu_ps(xb), acc[ti]);                                                \
                    acc[ti] = _mm256_fmadd_ps(v1, _mm256_loadu_ps(xb + 8), acc[ti]);                                            \
                    acc[ti] = _mm256_fmadd_ps(v2, _mm256_loadu_ps(xb + 16), acc[ti]);                                           \
                    acc[ti] = _mm256_fmadd_ps(v3, _mm256_loadu_ps(xb + 24), acc[ti]);                                           \
                }                                                                                                               \
            }                                                                                                                   \
            off += 256;                                                                                                         \
            p += 176;                                                                                                           \
        }                                                                                                                       \
        for (ti = 0; ti < (NT); ti++) {                                                                                         \
            y[(t0 + ti) * y_stride] = nx_hsum_ps(acc[ti]);                                                                      \
        }                                                                                                                       \
    }

NX_Q5_K_MANY(1)
NX_Q5_K_MANY(2)
NX_Q5_K_MANY(3)
NX_Q5_K_MANY(4)
NX_Q5_K_MANY(5)
NX_Q5_K_MANY(6)
NX_Q5_K_MANY(7)
NX_Q5_K_MANY(8)

NX_TARGET_AVX2 static void nx_q5_k_many(const unsigned char *NX_RESTRICT src, const float *NX_RESTRICT x, size_t cols,
                         float *NX_RESTRICT y, size_t y_stride, size_t t0, size_t nt)
{
    size_t done = 0;
    while (nt - done > 8) {
        nx_q5_k_many_8(src, x, cols, y, y_stride, t0 + done);
        done += 8;
    }
    switch (nt - done) {
    case 8: nx_q5_k_many_8(src, x, cols, y, y_stride, t0 + done); break;
    case 7: nx_q5_k_many_7(src, x, cols, y, y_stride, t0 + done); break;
    case 6: nx_q5_k_many_6(src, x, cols, y, y_stride, t0 + done); break;
    case 5: nx_q5_k_many_5(src, x, cols, y, y_stride, t0 + done); break;
    case 4: nx_q5_k_many_4(src, x, cols, y, y_stride, t0 + done); break;
    case 3: nx_q5_k_many_3(src, x, cols, y, y_stride, t0 + done); break;
    case 2: nx_q5_k_many_2(src, x, cols, y, y_stride, t0 + done); break;
    case 1: nx_q5_k_many_1(src, x, cols, y, y_stride, t0 + done); break;
    case 0: break;
    default: break;
    }
}

#define NX_Q4_0_MANY_I16(NT)                                                                                                                           \
    NX_TARGET_AVX2 static void nx_q4_0_many_i16_##NT(const unsigned char *NX_RESTRICT src, const int16_t *NX_RESTRICT xq, const float *NX_RESTRICT sx, \
                                 size_t cols, float *NX_RESTRICT y, size_t y_stride, size_t t0, int dual,                                              \
                                 bool accumulate)                                                                                                      \
    {                                                                                                                                                  \
        const __m128i m4 = _mm_set1_epi8(0x0F);                                                                                                        \
        const __m256i v8 = _mm256_set1_epi16(8);                                                                                                       \
        __m256 acc0[NT];                                                                                                                               \
        __m256 acc1[NT];                                                                                                                               \
        size_t ti;                                                                                                                                     \
        for (ti = 0; ti < (NT); ti++) {                                                                                                                \
            acc0[ti] = _mm256_setzero_ps();                                                                                                            \
            acc1[ti] = _mm256_setzero_ps();                                                                                                            \
        }                                                                                                                                              \
        size_t off = 0;                                                                                                                                \
        const unsigned char *p = src;                                                                                                                  \
        size_t blk = 0;                                                                                                                                \
        while (off < cols) {                                                                                                                           \
            __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p)));                                                                      \
            __m128i qs = _mm_loadu_si128((const __m128i *)(p + 2));                                                                                    \
            __m256i lo = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(qs, m4)), v8);                                                            \
            __m256i hi = _mm256_sub_epi16(                                                                                                             \
                _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(qs, 4), m4)), v8);                                                                   \
            __m256 *acc;                                                                                                                               \
            if (!dual) {                                                                                                                               \
                acc = acc0;                                                                                                                            \
            } else if ((blk & 1) == 0) {                                                                                                               \
                acc = acc0;                                                                                                                            \
            } else {                                                                                                                                   \
                acc = acc1;                                                                                                                            \
            }                                                                                                                                          \
            for (ti = 0; ti < (NT); ti++) {                                                                                                            \
                const int16_t *xb = xq + (t0 + ti) * cols + off;                                                                                       \
                __m256i x0 = _mm256_loadu_si256((const __m256i *)xb);                                                                                  \
                __m256i x1 = _mm256_loadu_si256((const __m256i *)(xb + 16));                                                                           \
                __m256i m0 = _mm256_madd_epi16(lo, x0);                                                                                                \
                __m256i m1 = _mm256_madd_epi16(hi, x1);                                                                                                \
                __m256i idot = _mm256_add_epi32(m0, m1);                                                                                               \
                acc[ti] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(idot), dv, acc[ti]);                                                                      \
            }                                                                                                                                          \
            off += 32;                                                                                                                                 \
            p += 18;                                                                                                                                   \
            blk += 1;                                                                                                                                  \
        }                                                                                                                                              \
        for (ti = 0; ti < (NT); ti++) {                                                                                                                \
            float *NX_RESTRICT yp = y + (t0 + ti) * y_stride;                                                                                          \
            __m256 a = _mm256_add_ps(acc0[ti], acc1[ti]);                                                                                              \
            float r = nx_hsum_ps(a) * sx[t0 + ti];                                                                                                     \
            *yp = accumulate ? (*yp + r) : r;                                                                                                          \
        }                                                                                                                                              \
    }

NX_Q4_0_MANY_I16(1)
NX_Q4_0_MANY_I16(2)
NX_Q4_0_MANY_I16(3)
NX_Q4_0_MANY_I16(4)
NX_Q4_0_MANY_I16(5)
NX_Q4_0_MANY_I16(6)
NX_Q4_0_MANY_I16(7)
NX_Q4_0_MANY_I16(8)

NX_TARGET_AVX2 static void nx_q4_0_many_i16(const unsigned char *NX_RESTRICT src, const int16_t *NX_RESTRICT xq, const float *NX_RESTRICT sx,
                             size_t cols, float *NX_RESTRICT y, size_t y_stride, size_t t0, size_t nt,
                             bool accumulate)
{
    const int dual = (nt <= 4);
    size_t done = 0;
    while (nt - done > 8) {
        nx_q4_0_many_i16_8(src, xq, sx, cols, y, y_stride, t0 + done, dual, accumulate);
        done += 8;
    }
    switch (nt - done) {
    case 8: nx_q4_0_many_i16_8(src, xq, sx, cols, y, y_stride, t0 + done, dual, accumulate); break;
    case 7: nx_q4_0_many_i16_7(src, xq, sx, cols, y, y_stride, t0 + done, dual, accumulate); break;
    case 6: nx_q4_0_many_i16_6(src, xq, sx, cols, y, y_stride, t0 + done, dual, accumulate); break;
    case 5: nx_q4_0_many_i16_5(src, xq, sx, cols, y, y_stride, t0 + done, dual, accumulate); break;
    case 4: nx_q4_0_many_i16_4(src, xq, sx, cols, y, y_stride, t0 + done, dual, accumulate); break;
    case 3: nx_q4_0_many_i16_3(src, xq, sx, cols, y, y_stride, t0 + done, dual, accumulate); break;
    case 2: nx_q4_0_many_i16_2(src, xq, sx, cols, y, y_stride, t0 + done, dual, accumulate); break;
    case 1: nx_q4_0_many_i16_1(src, xq, sx, cols, y, y_stride, t0 + done, dual, accumulate); break;
    case 0: break;
    default: break;
    }
}

#define NX_Q8_0_MANY_I16(NT)                                                                                                                           \
    NX_TARGET_AVX2 static void nx_q8_0_many_i16_##NT(const unsigned char *NX_RESTRICT src, const int16_t *NX_RESTRICT xq, const float *NX_RESTRICT sx, \
                                 size_t cols, float *NX_RESTRICT y, size_t y_stride, size_t t0,                                                        \
                                 bool accumulate)                                                                                                      \
    {                                                                                                                                                  \
        __m256 acc0[NT];                                                                                                                               \
        __m256 acc1[NT];                                                                                                                               \
        size_t ti;                                                                                                                                     \
        for (ti = 0; ti < (NT); ti++) {                                                                                                                \
            acc0[ti] = _mm256_setzero_ps();                                                                                                            \
            acc1[ti] = _mm256_setzero_ps();                                                                                                            \
        }                                                                                                                                              \
        size_t off = 0;                                                                                                                                \
        const unsigned char *p = src;                                                                                                                  \
        size_t blk = 0;                                                                                                                                \
        while (off < cols) {                                                                                                                           \
            __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p)));                                                                      \
            const unsigned char *qs = p + 2;                                                                                                           \
            __m256i q0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)qs));                                                                   \
            __m256i q1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(qs + 16)));                                                            \
            __m256 *acc = ((blk & 1) == 0) ? acc0 : acc1;                                                                                              \
            for (ti = 0; ti < (NT); ti++) {                                                                                                            \
                const int16_t *xb = xq + (t0 + ti) * cols + off;                                                                                       \
                __m256i x0 = _mm256_loadu_si256((const __m256i *)xb);                                                                                  \
                __m256i x1 = _mm256_loadu_si256((const __m256i *)(xb + 16));                                                                           \
                __m256i m0 = _mm256_madd_epi16(q0, x0);                                                                                                \
                __m256i m1 = _mm256_madd_epi16(q1, x1);                                                                                                \
                acc[ti] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m0), dv, acc[ti]);                                                                        \
                acc[ti] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m1), dv, acc[ti]);                                                                        \
            }                                                                                                                                          \
            off += 32;                                                                                                                                 \
            p += 34;                                                                                                                                   \
            blk += 1;                                                                                                                                  \
        }                                                                                                                                              \
        for (ti = 0; ti < (NT); ti++) {                                                                                                                \
            float *NX_RESTRICT yp = y + (t0 + ti) * y_stride;                                                                                          \
            __m256 a = _mm256_add_ps(acc0[ti], acc1[ti]);                                                                                              \
            float r = nx_hsum_ps(a) * sx[t0 + ti];                                                                                                     \
            *yp = accumulate ? (*yp + r) : r;                                                                                                          \
        }                                                                                                                                              \
    }

NX_Q8_0_MANY_I16(1)
NX_Q8_0_MANY_I16(2)
NX_Q8_0_MANY_I16(3)
NX_Q8_0_MANY_I16(4)
NX_Q8_0_MANY_I16(5)
NX_Q8_0_MANY_I16(6)
NX_Q8_0_MANY_I16(7)
NX_Q8_0_MANY_I16(8)

NX_TARGET_AVX2 static void nx_q8_0_many_i16(const unsigned char *NX_RESTRICT src, const int16_t *NX_RESTRICT xq, const float *NX_RESTRICT sx,
                             size_t cols, float *NX_RESTRICT y, size_t y_stride, size_t t0, size_t nt,
                             bool accumulate)
{
    size_t done = 0;
    while (nt - done > 8) {
        nx_q8_0_many_i16_8(src, xq, sx, cols, y, y_stride, t0 + done, accumulate);
        done += 8;
    }
    switch (nt - done) {
    case 8: nx_q8_0_many_i16_8(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 7: nx_q8_0_many_i16_7(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 6: nx_q8_0_many_i16_6(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 5: nx_q8_0_many_i16_5(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 4: nx_q8_0_many_i16_4(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 3: nx_q8_0_many_i16_3(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 2: nx_q8_0_many_i16_2(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 1: nx_q8_0_many_i16_1(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 0: break;
    default: break;
    }
}

#define NX_Q4_K_MANY_I16(NT)                                                                                                                           \
    NX_TARGET_AVX2 static void nx_q4_k_many_i16_##NT(const unsigned char *NX_RESTRICT src, const int16_t *NX_RESTRICT xq, const float *NX_RESTRICT sx, \
                                 size_t cols, float *NX_RESTRICT y, size_t y_stride, size_t t0,                                                        \
                                 bool accumulate)                                                                                                      \
    {                                                                                                                                                  \
        const __m256i m4 = _mm256_set1_epi8(0x0F);                                                                                                     \
        const __m256i ones = _mm256_set1_epi16(1);                                                                                                     \
        __m256 acc[NT];                                                                                                                                \
        size_t ti;                                                                                                                                     \
        for (ti = 0; ti < (NT); ti++) acc[ti] = _mm256_setzero_ps();                                                                                   \
        size_t off = 0;                                                                                                                                \
        const unsigned char *p = src;                                                                                                                  \
        while (off < cols) {                                                                                                                           \
            __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p)));                                                                      \
            __m256 dmv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p + 2)));                                                                 \
            const unsigned char *scales = p + 4;                                                                                                       \
            const unsigned char *qs = p + 16;                                                                                                          \
            size_t j;                                                                                                                                  \
            for (j = 0; j < 8; j++) {                                                                                                                  \
                uint8_t sc, mm;                                                                                                                        \
                nx_get_scale_min_k4(j, scales, &sc, &mm);                                                                                              \
                __m256 dsc = _mm256_mul_ps(dv, _mm256_set1_ps((float)sc));                                                                             \
                __m256 dmm = _mm256_mul_ps(dmv, _mm256_set1_ps((float)mm));                                                                            \
                const unsigned char *qptr = qs + 32 * (j / 2);                                                                                         \
                __m256i qb = _mm256_loadu_si256((const __m256i *)qptr);                                                                                \
                __m256i nib = ((j & 1) == 0) ? _mm256_and_si256(qb, m4)                                                                                \
                                             : _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);                                                         \
                __m256i lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(nib));                                                                        \
                __m256i hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(nib, 1));                                                                   \
                for (ti = 0; ti < (NT); ti++) {                                                                                                        \
                    const int16_t *xb = xq + (t0 + ti) * cols + off + j * 32;                                                                          \
                    __m256i x0 = _mm256_loadu_si256((const __m256i *)xb);                                                                              \
                    __m256i x1 = _mm256_loadu_si256((const __m256i *)(xb + 16));                                                                       \
                    __m256i idot = _mm256_add_epi32(_mm256_madd_epi16(lo, x0),                                                                         \
                                                    _mm256_madd_epi16(hi, x1));                                                                        \
                    __m256i sdot = _mm256_add_epi32(_mm256_madd_epi16(ones, x0),                                                                       \
                                                    _mm256_madd_epi16(ones, x1));                                                                      \
                    acc[ti] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(idot), dsc, acc[ti]);                                                                 \
                    acc[ti] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(sdot), dmm, acc[ti]);                                                                \
                }                                                                                                                                      \
            }                                                                                                                                          \
            off += 256;                                                                                                                                \
            p += 144;                                                                                                                                  \
        }                                                                                                                                              \
        for (ti = 0; ti < (NT); ti++) {                                                                                                                \
            float *NX_RESTRICT yp = y + (t0 + ti) * y_stride;                                                                                          \
            float r = nx_hsum_ps(acc[ti]) * sx[t0 + ti];                                                                                               \
            *yp = accumulate ? (*yp + r) : r;                                                                                                          \
        }                                                                                                                                              \
    }

NX_Q4_K_MANY_I16(1)
NX_Q4_K_MANY_I16(2)
NX_Q4_K_MANY_I16(3)
NX_Q4_K_MANY_I16(4)
NX_Q4_K_MANY_I16(5)
NX_Q4_K_MANY_I16(6)
NX_Q4_K_MANY_I16(7)
NX_Q4_K_MANY_I16(8)

NX_TARGET_AVX2 static void nx_q4_k_many_i16(const unsigned char *NX_RESTRICT src, const int16_t *NX_RESTRICT xq, const float *NX_RESTRICT sx,
                             size_t cols, float *NX_RESTRICT y, size_t y_stride, size_t t0, size_t nt,
                             bool accumulate)
{
    size_t done = 0;
    while (nt - done > 8) {
        nx_q4_k_many_i16_8(src, xq, sx, cols, y, y_stride, t0 + done, accumulate);
        done += 8;
    }
    switch (nt - done) {
    case 8: nx_q4_k_many_i16_8(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 7: nx_q4_k_many_i16_7(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 6: nx_q4_k_many_i16_6(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 5: nx_q4_k_many_i16_5(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 4: nx_q4_k_many_i16_4(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 3: nx_q4_k_many_i16_3(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 2: nx_q4_k_many_i16_2(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 1: nx_q4_k_many_i16_1(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 0: break;
    default: break;
    }
}

#define NX_Q5_K_MANY_I16(NT)                                                                                                                           \
    NX_TARGET_AVX2 static void nx_q5_k_many_i16_##NT(const unsigned char *NX_RESTRICT src, const int16_t *NX_RESTRICT xq, const float *NX_RESTRICT sx, \
                                 size_t cols, float *NX_RESTRICT y, size_t y_stride, size_t t0,                                                        \
                                 bool accumulate)                                                                                                      \
    {                                                                                                                                                  \
        const __m256i m4 = _mm256_set1_epi8(0x0F);                                                                                                     \
        const __m256i ones = _mm256_set1_epi16(1);                                                                                                     \
        const __m256i ones16 = _mm256_set1_epi16(0x0101);                                                                                              \
        __m256 acc[NT];                                                                                                                                \
        size_t ti;                                                                                                                                     \
        for (ti = 0; ti < (NT); ti++) acc[ti] = _mm256_setzero_ps();                                                                                   \
        size_t off = 0;                                                                                                                                \
        const unsigned char *p = src;                                                                                                                  \
        while (off < cols) {                                                                                                                           \
            __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p)));                                                                      \
            __m256 dmv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p + 2)));                                                                 \
            const unsigned char *scales = p + 4;                                                                                                       \
            const unsigned char *qh = p + 16;                                                                                                          \
            const unsigned char *qs = p + 48;                                                                                                          \
            __m256i qhb = _mm256_loadu_si256((const __m256i *)qh);                                                                                     \
            size_t j;                                                                                                                                  \
            for (j = 0; j < 8; j++) {                                                                                                                  \
                uint8_t sc, mm;                                                                                                                        \
                nx_get_scale_min_k4(j, scales, &sc, &mm);                                                                                              \
                __m256 dsc = _mm256_mul_ps(dv, _mm256_set1_ps((float)sc));                                                                             \
                __m256 dmm = _mm256_mul_ps(dmv, _mm256_set1_ps((float)mm));                                                                            \
                const unsigned char *qptr = qs + 32 * (j / 2);                                                                                         \
                __m256i qb = _mm256_loadu_si256((const __m256i *)qptr);                                                                                \
                __m256i lo = ((j & 1) == 0) ? _mm256_and_si256(qb, m4)                                                                                 \
                                           : _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);                                                           \
                __m256i shifted;                                                                                                                       \
                switch (j) {                                                                                                                           \
                case 0: shifted = qhb; break;                                                                                                          \
                case 1: shifted = _mm256_srli_epi16(qhb, 1); break;                                                                                    \
                case 2: shifted = _mm256_srli_epi16(qhb, 2); break;                                                                                    \
                case 3: shifted = _mm256_srli_epi16(qhb, 3); break;                                                                                    \
                case 4: shifted = _mm256_srli_epi16(qhb, 4); break;                                                                                    \
                case 5: shifted = _mm256_srli_epi16(qhb, 5); break;                                                                                    \
                case 6: shifted = _mm256_srli_epi16(qhb, 6); break;                                                                                    \
                default: shifted = _mm256_srli_epi16(qhb, 7); break;                                                                                   \
                }                                                                                                                                      \
                __m256i bit = _mm256_and_si256(shifted, ones16);                                                                                       \
                __m256i val = _mm256_or_si256(lo, _mm256_slli_epi16(bit, 4));                                                                          \
                __m256i q0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(val));                                                                        \
                __m256i q1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(val, 1));                                                                   \
                for (ti = 0; ti < (NT); ti++) {                                                                                                        \
                    const int16_t *xb = xq + (t0 + ti) * cols + off + j * 32;                                                                          \
                    __m256i x0 = _mm256_loadu_si256((const __m256i *)xb);                                                                              \
                    __m256i x1 = _mm256_loadu_si256((const __m256i *)(xb + 16));                                                                       \
                    __m256i idot = _mm256_add_epi32(_mm256_madd_epi16(q0, x0),                                                                         \
                                                    _mm256_madd_epi16(q1, x1));                                                                        \
                    __m256i sdot = _mm256_add_epi32(_mm256_madd_epi16(ones, x0),                                                                       \
                                                    _mm256_madd_epi16(ones, x1));                                                                      \
                    acc[ti] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(idot), dsc, acc[ti]);                                                                 \
                    acc[ti] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(sdot), dmm, acc[ti]);                                                                \
                }                                                                                                                                      \
            }                                                                                                                                          \
            off += 256;                                                                                                                                \
            p += 176;                                                                                                                                  \
        }                                                                                                                                              \
        for (ti = 0; ti < (NT); ti++) {                                                                                                                \
            float *NX_RESTRICT yp = y + (t0 + ti) * y_stride;                                                                                          \
            float r = nx_hsum_ps(acc[ti]) * sx[t0 + ti];                                                                                               \
            *yp = accumulate ? (*yp + r) : r;                                                                                                          \
        }                                                                                                                                              \
    }

NX_Q5_K_MANY_I16(1)
NX_Q5_K_MANY_I16(2)
NX_Q5_K_MANY_I16(3)
NX_Q5_K_MANY_I16(4)
NX_Q5_K_MANY_I16(5)
NX_Q5_K_MANY_I16(6)
NX_Q5_K_MANY_I16(7)
NX_Q5_K_MANY_I16(8)

NX_TARGET_AVX2 static void nx_q5_k_many_i16(const unsigned char *NX_RESTRICT src, const int16_t *NX_RESTRICT xq, const float *NX_RESTRICT sx,
                             size_t cols, float *NX_RESTRICT y, size_t y_stride, size_t t0, size_t nt,
                             bool accumulate)
{
    size_t done = 0;
    while (nt - done > 8) {
        nx_q5_k_many_i16_8(src, xq, sx, cols, y, y_stride, t0 + done, accumulate);
        done += 8;
    }
    switch (nt - done) {
    case 8: nx_q5_k_many_i16_8(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 7: nx_q5_k_many_i16_7(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 6: nx_q5_k_many_i16_6(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 5: nx_q5_k_many_i16_5(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 4: nx_q5_k_many_i16_4(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 3: nx_q5_k_many_i16_3(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 2: nx_q5_k_many_i16_2(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 1: nx_q5_k_many_i16_1(src, xq, sx, cols, y, y_stride, t0 + done, accumulate); break;
    case 0: break;
    default: break;
    }
}

#define NX_PR_BLOCKS 8

#define NX_Q4_0_ROWS_I16(R)                                                                  \
    NX_TARGET_AVX2 static void nx_q4_0_rows_i16_##R(const unsigned char *NX_RESTRICT src, size_t row_bytes,  \
                                     const int16_t *NX_RESTRICT xq, float scale,              \
                                     size_t cols, float *NX_RESTRICT y, bool accumulate)                                        \
    {                                                                                        \
        const __m128i m4 = _mm_set1_epi8(0x0F);                                              \
        const __m256i v8 = _mm256_set1_epi16(8);                                             \
        __m256 acc[R];                                                                       \
        size_t r;                                                                            \
        for (r = 0; r < (R); r++) acc[r] = _mm256_setzero_ps();                              \
        size_t off = 0;                                                                      \
        const unsigned char *p = src;                                                        \
        size_t pf;                                                                           \
        {                                                                                    \
            int pfv = nx_config()->prefetch_bytes;                                           \
            pf = (pfv > 0) ? (size_t)pfv : 0;                                                \
        }                                                                                    \
        while (off < cols) {                                                                 \
            if (pf > 0 && (off & (NX_PR_BLOCKS - 1)) == 0 && off > 0) {                      \
                for (r = 0; r < (R); r++) {                                                  \
                    _mm_prefetch((const char *)(p + r * row_bytes + pf), _MM_HINT_T0);       \
                }                                                                            \
            }                                                                                \
            __m256i x0 = _mm256_loadu_si256((const __m256i *)(xq + off));                    \
            __m256i x1 = _mm256_loadu_si256((const __m256i *)(xq + off + 16));               \
            for (r = 0; r < (R); r++) {                                                      \
                const unsigned char *q = p + r * row_bytes;                                  \
                __m256 dv = _mm256_cvtph_ps(                                                 \
                    _mm_set1_epi16((int16_t)nx_load_u16(q)));                                \
                __m128i qs = _mm_loadu_si128((const __m128i *)(q + 2));                      \
                __m256i lo = _mm256_sub_epi16(                                               \
                    _mm256_cvtepu8_epi16(_mm_and_si128(qs, m4)), v8);                        \
                __m256i hi = _mm256_sub_epi16(                                               \
                    _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(qs, 4), m4)), v8);     \
                __m256i m0 = _mm256_madd_epi16(lo, x0);                                      \
                __m256i m1 = _mm256_madd_epi16(hi, x1);                                      \
                acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m0), dv, acc[r]);                \
                acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m1), dv, acc[r]);                \
            }                                                                                \
            off += 32;                                                                       \
            p += 18;                                                                         \
        }                                                                                    \
        for (r = 0; r < (R); r++) {                                                          \
            float *NX_RESTRICT yp = y + r;                                                               \
            float v = nx_hsum_ps(acc[r]) * scale;                                            \
            *yp = accumulate ? (*yp + v) : v;                                                \
        }                                                                                    \
    }

NX_Q4_0_ROWS_I16(4)
NX_Q4_0_ROWS_I16(8)

#define NX_Q8_0_ROWS_I16(R)                                                                  \
    NX_TARGET_AVX2 static void nx_q8_0_rows_i16_##R(const unsigned char *NX_RESTRICT src, size_t row_bytes,              \
                                     const int16_t *NX_RESTRICT xq, float scale, size_t cols, float *NX_RESTRICT y,   \
                                     bool accumulate)                                        \
    {                                                                                        \
        __m256 acc[R];                                                                       \
        size_t r;                                                                            \
        for (r = 0; r < (R); r++) acc[r] = _mm256_setzero_ps();                              \
        size_t off = 0;                                                                      \
        const unsigned char *p = src;                                                        \
        while (off < cols) {                                                                 \
            __m256i x0 = _mm256_loadu_si256((const __m256i *)(xq + off));                    \
            __m256i x1 = _mm256_loadu_si256((const __m256i *)(xq + off + 16));               \
            for (r = 0; r < (R); r++) {                                                      \
                const unsigned char *q = p + r * row_bytes;                                  \
                __m256 dv = _mm256_cvtph_ps(                                                 \
                    _mm_set1_epi16((int16_t)nx_load_u16(q)));                                \
                __m256i q0 = _mm256_cvtepi8_epi16(                                           \
                    _mm_loadu_si128((const __m128i *)(q + 2)));                             \
                __m256i q1 = _mm256_cvtepi8_epi16(                                           \
                    _mm_loadu_si128((const __m128i *)(q + 18)));                             \
                __m256i m0 = _mm256_madd_epi16(q0, x0);                                      \
                __m256i m1 = _mm256_madd_epi16(q1, x1);                                      \
                acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m0), dv, acc[r]);                \
                acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m1), dv, acc[r]);                \
            }                                                                                \
            off += 32;                                                                       \
            p += 34;                                                                         \
        }                                                                                    \
        for (r = 0; r < (R); r++) {                                                          \
            float *NX_RESTRICT yp = y + r;                                                               \
            float v = nx_hsum_ps(acc[r]) * scale;                                            \
            *yp = accumulate ? (*yp + v) : v;                                                \
        }                                                                                    \
    }

NX_Q8_0_ROWS_I16(4)
NX_Q8_0_ROWS_I16(8)

#define NX_Q4_K_ROWS_I16(R)                                                                  \
    NX_TARGET_AVX2 static void nx_q4_k_rows_i16_##R(const unsigned char *NX_RESTRICT src, size_t row_bytes,  \
                                     const int16_t *NX_RESTRICT xq, float scale,              \
                                     size_t cols, float *NX_RESTRICT y, bool accumulate)                                        \
    {                                                                                        \
        const __m256i m4 = _mm256_set1_epi8(0x0F);                                           \
        const __m256i ones = _mm256_set1_epi16(1);                                           \
        __m256 acc[R];                                                                       \
        __m256 dvr[R];                                                                       \
        __m256 dmvr[R];                                                                      \
        size_t r;                                                                            \
        for (r = 0; r < (R); r++) acc[r] = _mm256_setzero_ps();                              \
        size_t off = 0;                                                                      \
        const unsigned char *p = src;                                                        \
        while (off < cols) {                                                                 \
            for (r = 0; r < (R); r++) {                                                      \
                const unsigned char *q = p + r * row_bytes;                                  \
                dvr[r] = _mm256_cvtph_ps(                                                    \
                    _mm_set1_epi16((int16_t)nx_load_u16(q)));                                \
                dmvr[r] = _mm256_cvtph_ps(                                                   \
                    _mm_set1_epi16((int16_t)nx_load_u16(q + 2)));                            \
            }                                                                                \
            size_t j;                                                                        \
            for (j = 0; j < 8; j++) {                                                        \
                const int16_t *xb = xq + off + j * 32;                                       \
                __m256i x0 = _mm256_loadu_si256((const __m256i *)xb);                        \
                __m256i x1 = _mm256_loadu_si256((const __m256i *)(xb + 16));                 \
                __m256 sdot = _mm256_cvtepi32_ps(_mm256_add_epi32(                           \
                    _mm256_madd_epi16(ones, x0), _mm256_madd_epi16(ones, x1)));              \
                for (r = 0; r < (R); r++) {                                                  \
                    const unsigned char *q = p + r * row_bytes;                              \
                    uint8_t sc, mm;                                                          \
                    nx_get_scale_min_k4(j, q + 4, &sc, &mm);                                 \
                    __m256 dsc = _mm256_mul_ps(dvr[r], _mm256_set1_ps((float)sc));           \
                    __m256 dmm = _mm256_mul_ps(dmvr[r], _mm256_set1_ps((float)mm));          \
                    __m256i qb = _mm256_loadu_si256(                                         \
                        (const __m256i *)(q + 16 + 32 * (j / 2)));                            \
                    __m256i nib = ((j & 1) == 0) ? _mm256_and_si256(qb, m4)                  \
                                                 : _mm256_and_si256(                         \
                                                       _mm256_srli_epi16(qb, 4), m4);        \
                    __m256i lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(nib));          \
                    __m256i hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(nib, 1));     \
                    __m256i idot = _mm256_add_epi32(_mm256_madd_epi16(lo, x0),                \
                                                    _mm256_madd_epi16(hi, x1));              \
                    acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(idot), dsc, acc[r]);         \
                    acc[r] = _mm256_fnmadd_ps(sdot, dmm, acc[r]);                            \
                }                                                                            \
            }                                                                                \
            off += 256;                                                                      \
            p += 144;                                                                        \
        }                                                                                    \
        for (r = 0; r < (R); r++) {                                                          \
            float *NX_RESTRICT yp = y + r;                                                               \
            float v = nx_hsum_ps(acc[r]) * scale;                                            \
            *yp = accumulate ? (*yp + v) : v;                                                \
        }                                                                                    \
    }

NX_Q4_K_ROWS_I16(4)
NX_Q4_K_ROWS_I16(8)

#define NX_Q5_K_ROWS_I16(R)                                                                  \
    NX_TARGET_AVX2 static void nx_q5_k_rows_i16_##R(const unsigned char *NX_RESTRICT src, size_t row_bytes,              \
                                     const int16_t *NX_RESTRICT xq, float scale, size_t cols, float *NX_RESTRICT y,   \
                                     bool accumulate)                                        \
    {                                                                                        \
        const __m256i m4 = _mm256_set1_epi8(0x0F);                                           \
        const __m256i ones = _mm256_set1_epi16(1);                                           \
        const __m256i ones16 = _mm256_set1_epi16(0x0101);                                    \
        __m256 acc[R];                                                                       \
        __m256 dvr[R];                                                                       \
        __m256 dmvr[R];                                                                      \
        size_t r;                                                                            \
        for (r = 0; r < (R); r++) acc[r] = _mm256_setzero_ps();                              \
        size_t off = 0;                                                                      \
        const unsigned char *p = src;                                                        \
        while (off < cols) {                                                                 \
            for (r = 0; r < (R); r++) {                                                      \
                const unsigned char *q = p + r * row_bytes;                                  \
                dvr[r] = _mm256_cvtph_ps(                                                    \
                    _mm_set1_epi16((int16_t)nx_load_u16(q)));                                \
                dmvr[r] = _mm256_cvtph_ps(                                                   \
                    _mm_set1_epi16((int16_t)nx_load_u16(q + 2)));                            \
            }                                                                                \
            size_t j;                                                                        \
            for (j = 0; j < 8; j++) {                                                        \
                const int16_t *xb = xq + off + j * 32;                                       \
                __m256i x0 = _mm256_loadu_si256((const __m256i *)xb);                        \
                __m256i x1 = _mm256_loadu_si256((const __m256i *)(xb + 16));                 \
                __m256 sdot = _mm256_cvtepi32_ps(_mm256_add_epi32(                           \
                    _mm256_madd_epi16(ones, x0), _mm256_madd_epi16(ones, x1)));              \
                for (r = 0; r < (R); r++) {                                                  \
                    const unsigned char *q = p + r * row_bytes;                              \
                    uint8_t sc, mm;                                                          \
                    nx_get_scale_min_k4(j, q + 4, &sc, &mm);                                 \
                    __m256 dsc = _mm256_mul_ps(dvr[r], _mm256_set1_ps((float)sc));           \
                    __m256 dmm = _mm256_mul_ps(dmvr[r], _mm256_set1_ps((float)mm));          \
                    __m256i qhb = _mm256_loadu_si256((const __m256i *)(q + 16));             \
                    __m256i qb = _mm256_loadu_si256(                                          \
                        (const __m256i *)(q + 48 + 32 * (j / 2)));                            \
                    __m256i lo = ((j & 1) == 0) ? _mm256_and_si256(qb, m4)                  \
                                                : _mm256_and_si256(                          \
                                                      _mm256_srli_epi16(qb, 4), m4);         \
                    __m256i shifted;                                                         \
                    switch (j) {                                                             \
                    case 0: shifted = qhb; break;                                            \
                    case 1: shifted = _mm256_srli_epi16(qhb, 1); break;                      \
                    case 2: shifted = _mm256_srli_epi16(qhb, 2); break;                      \
                    case 3: shifted = _mm256_srli_epi16(qhb, 3); break;                      \
                    case 4: shifted = _mm256_srli_epi16(qhb, 4); break;                      \
                    case 5: shifted = _mm256_srli_epi16(qhb, 5); break;                      \
                    case 6: shifted = _mm256_srli_epi16(qhb, 6); break;                      \
                    default: shifted = _mm256_srli_epi16(qhb, 7); break;                     \
                    }                                                                        \
                    __m256i bit = _mm256_and_si256(shifted, ones16);                         \
                    __m256i val = _mm256_or_si256(lo, _mm256_slli_epi16(bit, 4));            \
                    __m256i q0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(val));          \
                    __m256i q1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(val, 1));     \
                    __m256i idot = _mm256_add_epi32(_mm256_madd_epi16(q0, x0),                \
                                                    _mm256_madd_epi16(q1, x1));              \
                    acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(idot), dsc, acc[r]);         \
                    acc[r] = _mm256_fnmadd_ps(sdot, dmm, acc[r]);                            \
                }                                                                            \
            }                                                                                \
            off += 256;                                                                      \
            p += 176;                                                                        \
        }                                                                                    \
        for (r = 0; r < (R); r++) {                                                          \
            float *NX_RESTRICT yp = y + r;                                                               \
            float v = nx_hsum_ps(acc[r]) * scale;                                            \
            *yp = accumulate ? (*yp + v) : v;                                                \
        }                                                                                    \
    }

NX_Q5_K_ROWS_I16(4)
NX_Q5_K_ROWS_I16(8)

#define NX_Q4_0_PAIRS_I16(P)                                                                 \
    NX_TARGET_AVX2 static void nx_q4_0_pairs_i16_##P(const unsigned char *NX_RESTRICT src, const int16_t *NX_RESTRICT xp,            \
                                      size_t pair_stride, const float *NX_RESTRICT sx, size_t cols,      \
                                      float *NX_RESTRICT y, size_t y_stride, bool accumulate)            \
    {                                                                                        \
        const __m128i m4 = _mm_set1_epi8(0x0F);                                              \
        const __m256i v8 = _mm256_set1_epi16(8);                                             \
        const int16_t *xp_base[P];                                                           \
        __m256 acc[P];                                                                       \
        size_t b;                                                                            \
        for (b = 0; b < (P); b++) {                                                          \
            xp_base[b] = xp + b * pair_stride;                                               \
            acc[b] = _mm256_setzero_ps();                                                    \
        }                                                                                    \
        size_t off = 0;                                                                      \
        const unsigned char *p = src;                                                        \
        while (off < cols) {                                                                 \
            __m256 dv = _mm256_cvtph_ps(                                                     \
                _mm_set1_epi16((int16_t)nx_load_u16(p)));                                    \
            __m128i qs = _mm_loadu_si128((const __m128i *)(p + 2));                          \
            __m256i lo = _mm256_sub_epi16(                                                   \
                _mm256_cvtepu8_epi16(_mm_and_si128(qs, m4)), v8);                            \
            __m256i hi = _mm256_sub_epi16(                                                   \
                _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(qs, 4), m4)), v8);         \
            __m256i l0 = _mm256_permute2x128_si256(lo, lo, 0x00);                            \
            __m256i l1 = _mm256_permute2x128_si256(lo, lo, 0x11);                            \
            __m256i h0 = _mm256_permute2x128_si256(hi, hi, 0x00);                            \
            __m256i h1 = _mm256_permute2x128_si256(hi, hi, 0x11);                            \
            for (b = 0; b < (P); b++) {                                                      \
                const int16_t *base = xp_base[b] + off * 2;                                  \
                __m256i m0 = _mm256_madd_epi16(                                              \
                    l0, _mm256_loadu_si256((const __m256i *)base));                          \
                __m256i m1 = _mm256_madd_epi16(                                              \
                    l1, _mm256_loadu_si256((const __m256i *)(base + 16)));                   \
                __m256i m2 = _mm256_madd_epi16(                                              \
                    h0, _mm256_loadu_si256((const __m256i *)(base + 32)));                   \
                __m256i m3 = _mm256_madd_epi16(                                              \
                    h1, _mm256_loadu_si256((const __m256i *)(base + 48)));                   \
                __m256i m = _mm256_add_epi32(_mm256_add_epi32(m0, m1),                       \
                                             _mm256_add_epi32(m2, m3));                      \
                acc[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m), dv, acc[b]);                 \
            }                                                                                \
            off += 32;                                                                       \
            p += 18;                                                                         \
        }                                                                                    \
        for (b = 0; b < (P); b++) {                                                          \
            float sa = nx_hsum4(_mm256_castps256_ps128(acc[b])) * sx[2 * b];                 \
            float sb = nx_hsum4(_mm256_extractf128_ps(acc[b], 1)) * sx[2 * b + 1];           \
            float *NX_RESTRICT ya = y + 2 * b * y_stride;                                                \
            float *NX_RESTRICT yb = y + (2 * b + 1) * y_stride;                                          \
            *ya = accumulate ? (*ya + sa) : sa;                                              \
            *yb = accumulate ? (*yb + sb) : sb;                                              \
        }                                                                                    \
    }

NX_Q4_0_PAIRS_I16(1)
NX_Q4_0_PAIRS_I16(2)
NX_Q4_0_PAIRS_I16(3)
NX_Q4_0_PAIRS_I16(4)
NX_Q4_0_PAIRS_I16(5)
NX_Q4_0_PAIRS_I16(6)
NX_Q4_0_PAIRS_I16(7)
NX_Q4_0_PAIRS_I16(8)
NX_Q4_0_PAIRS_I16(9)
NX_Q4_0_PAIRS_I16(10)
NX_Q4_0_PAIRS_I16(11)
NX_Q4_0_PAIRS_I16(12)
NX_Q4_0_PAIRS_I16(13)
NX_Q4_0_PAIRS_I16(14)
NX_Q4_0_PAIRS_I16(15)
NX_Q4_0_PAIRS_I16(16)

#define NX_Q4_0_PAIRS_ROWS_I16(R)                                                            \
    NX_TARGET_AVX2 static void nx_q4_0_pairs_rows_i16_##R(const unsigned char *NX_RESTRICT src, size_t row_bytes,        \
                                           const int16_t *NX_RESTRICT xp, size_t pair_stride,            \
                                           const float *NX_RESTRICT sx, size_t cols, float *NX_RESTRICT y,           \
                                           size_t y_stride, bool accumulate)                   \
    {                                                                                        \
        const __m128i m4 = _mm_set1_epi8(0x0F);                                              \
        const __m256i v8 = _mm256_set1_epi16(8);                                             \
        __m256 acc[R];                                                                       \
        size_t r;                                                                            \
        (void)pair_stride;                                                                   \
        for (r = 0; r < (R); r++) acc[r] = _mm256_setzero_ps();                              \
        size_t off = 0;                                                                      \
        const unsigned char *p = src;                                                        \
        while (off < cols) {                                                                 \
            const int16_t *base = xp + off * 2;                                              \
            __m256i x0 = _mm256_loadu_si256((const __m256i *)base);                          \
            __m256i x1 = _mm256_loadu_si256((const __m256i *)(base + 16));                   \
            __m256i x2 = _mm256_loadu_si256((const __m256i *)(base + 32));                   \
            __m256i x3 = _mm256_loadu_si256((const __m256i *)(base + 48));                   \
            for (r = 0; r < (R); r++) {                                                      \
                const unsigned char *q = p + r * row_bytes;                                  \
                __m256 dv = _mm256_cvtph_ps(                                                 \
                    _mm_set1_epi16((int16_t)nx_load_u16(q)));                                \
                __m128i qs = _mm_loadu_si128((const __m128i *)(q + 2));                      \
                __m256i lo = _mm256_sub_epi16(                                               \
                    _mm256_cvtepu8_epi16(_mm_and_si128(qs, m4)), v8);                        \
                __m256i hi = _mm256_sub_epi16(                                               \
                    _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(qs, 4), m4)), v8);     \
                __m256i l0 = _mm256_permute2x128_si256(lo, lo, 0x00);                        \
                __m256i l1 = _mm256_permute2x128_si256(lo, lo, 0x11);                        \
                __m256i h0 = _mm256_permute2x128_si256(hi, hi, 0x00);                        \
                __m256i h1 = _mm256_permute2x128_si256(hi, hi, 0x11);                        \
                __m256i m0 = _mm256_madd_epi16(l0, x0);                                      \
                __m256i m1 = _mm256_madd_epi16(l1, x1);                                      \
                __m256i m2 = _mm256_madd_epi16(h0, x2);                                      \
                __m256i m3 = _mm256_madd_epi16(h1, x3);                                      \
                __m256i m = _mm256_add_epi32(_mm256_add_epi32(m0, m1),                       \
                                             _mm256_add_epi32(m2, m3));                      \
                acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m), dv, acc[r]);                 \
            }                                                                                \
            off += 32;                                                                       \
            p += 18;                                                                         \
        }                                                                                    \
        {                                                                                    \
            float s0 = sx[0];                                                                \
            float s1 = sx[1];                                                                \
            for (r = 0; r < (R); r++) {                                                      \
                __m256 a = acc[r];                                                           \
                float sa = nx_hsum4(_mm256_castps256_ps128(a)) * s0;                         \
                float sb = nx_hsum4(_mm256_extractf128_ps(a, 1)) * s1;                       \
                float *NX_RESTRICT y0 = y + r;                                                           \
                float *NX_RESTRICT y1 = y + y_stride + r;                                                \
                *y0 = accumulate ? (*y0 + sa) : sa;                                          \
                *y1 = accumulate ? (*y1 + sb) : sb;                                          \
            }                                                                                \
        }                                                                                    \
    }

NX_Q4_0_PAIRS_ROWS_I16(4)
NX_Q4_0_PAIRS_ROWS_I16(8)

NX_TARGET_AVX2 static void nx_q4_0_rows_i16_seq(
    const unsigned char *NX_RESTRICT base, size_t row_bytes,
    const int16_t *NX_RESTRICT xq, float scale,
    size_t n_rows, size_t cols, float *NX_RESTRICT y, bool accumulate)
{
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i v8 = _mm256_set1_epi16(8);
    size_t r;
    for (r = 0; r < n_rows; r++) {
        const unsigned char *p = base + r * row_bytes;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        size_t off = 0;
        while (off + 128 <= cols) {
            _mm_prefetch((const char *)(p + 768), _MM_HINT_T0);
            _mm_prefetch((const char *)(p + 832), _MM_HINT_T0);
            {
                __m256 dv0 = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p)));
                __m128i qs0 = _mm_loadu_si128((const __m128i *)(p + 2));
                __m256i lo0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(qs0, m4)), v8);
                __m256i hi0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(qs0, 4), m4)), v8);
                __m256i m0 = _mm256_add_epi32(
                    _mm256_madd_epi16(lo0, _mm256_loadu_si256((const __m256i *)(xq + off))),
                    _mm256_madd_epi16(hi0, _mm256_loadu_si256((const __m256i *)(xq + off + 16))));
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m0), dv0, acc0);
            }
            {
                const unsigned char *p1 = p + 18;
                __m256 dv1 = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p1)));
                __m128i qs1 = _mm_loadu_si128((const __m128i *)(p1 + 2));
                __m256i lo1 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(qs1, m4)), v8);
                __m256i hi1 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(qs1, 4), m4)), v8);
                __m256i m1 = _mm256_add_epi32(
                    _mm256_madd_epi16(lo1, _mm256_loadu_si256((const __m256i *)(xq + off + 32))),
                    _mm256_madd_epi16(hi1, _mm256_loadu_si256((const __m256i *)(xq + off + 48))));
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m1), dv1, acc1);
            }
            {
                const unsigned char *p2 = p + 36;
                __m256 dv2 = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p2)));
                __m128i qs2 = _mm_loadu_si128((const __m128i *)(p2 + 2));
                __m256i lo2 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(qs2, m4)), v8);
                __m256i hi2 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(qs2, 4), m4)), v8);
                __m256i m2 = _mm256_add_epi32(
                    _mm256_madd_epi16(lo2, _mm256_loadu_si256((const __m256i *)(xq + off + 64))),
                    _mm256_madd_epi16(hi2, _mm256_loadu_si256((const __m256i *)(xq + off + 80))));
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m2), dv2, acc0);
            }
            {
                const unsigned char *p3 = p + 54;
                __m256 dv3 = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p3)));
                __m128i qs3 = _mm_loadu_si128((const __m128i *)(p3 + 2));
                __m256i lo3 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(qs3, m4)), v8);
                __m256i hi3 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(qs3, 4), m4)), v8);
                __m256i m3 = _mm256_add_epi32(
                    _mm256_madd_epi16(lo3, _mm256_loadu_si256((const __m256i *)(xq + off + 96))),
                    _mm256_madd_epi16(hi3, _mm256_loadu_si256((const __m256i *)(xq + off + 112))));
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m3), dv3, acc1);
            }
            off += 128;
            p += 72;
        }
        while (off < cols) {
            __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p)));
            __m128i qs = _mm_loadu_si128((const __m128i *)(p + 2));
            __m256i lo = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(qs, m4)), v8);
            __m256i hi = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(qs, 4), m4)), v8);
            __m256i m = _mm256_add_epi32(
                _mm256_madd_epi16(lo, _mm256_loadu_si256((const __m256i *)(xq + off))),
                _mm256_madd_epi16(hi, _mm256_loadu_si256((const __m256i *)(xq + off + 16))));
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m), dv, acc0);
            off += 32;
            p += 18;
        }
        {
            float v = nx_hsum_ps(_mm256_add_ps(acc0, acc1)) * scale;
            y[r] = accumulate ? (y[r] + v) : v;
        }
    }
}

NX_TARGET_AVX2 static void nx_q4_0_pairs_i16_1_seq(
    const unsigned char *NX_RESTRICT base, size_t row_bytes,
    const int16_t *NX_RESTRICT xp, const float *NX_RESTRICT sx,
    size_t n_rows, size_t cols, float *NX_RESTRICT y, size_t y_stride,
    bool accumulate)
{
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i v8 = _mm256_set1_epi16(8);
    const float s0 = sx[0];
    const float s1 = sx[1];
    size_t r;
    for (r = 0; r < n_rows; r++) {
        const unsigned char *p = base + r * row_bytes;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        size_t off = 0;
        while (off + 64 <= cols) {
            _mm_prefetch((const char *)(p + 576), _MM_HINT_T0);
            _mm_prefetch((const char *)(p + 640), _MM_HINT_T0);
            {
                const int16_t *xb = xp + off * 2;
                __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p)));
                __m128i qs = _mm_loadu_si128((const __m128i *)(p + 2));
                __m256i lo = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(qs, m4)), v8);
                __m256i hi = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(qs, 4), m4)), v8);
                __m256i m0 = _mm256_madd_epi16(_mm256_permute2x128_si256(lo, lo, 0x00), _mm256_loadu_si256((const __m256i *)(xb + 0)));
                __m256i m1 = _mm256_madd_epi16(_mm256_permute2x128_si256(lo, lo, 0x11), _mm256_loadu_si256((const __m256i *)(xb + 16)));
                __m256i m2 = _mm256_madd_epi16(_mm256_permute2x128_si256(hi, hi, 0x00), _mm256_loadu_si256((const __m256i *)(xb + 32)));
                __m256i m3 = _mm256_madd_epi16(_mm256_permute2x128_si256(hi, hi, 0x11), _mm256_loadu_si256((const __m256i *)(xb + 48)));
                __m256i m = _mm256_add_epi32(_mm256_add_epi32(m0, m1), _mm256_add_epi32(m2, m3));
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m), dv, acc0);
            }
            {
                const unsigned char *p1 = p + 18;
                const int16_t *xb = xp + (off + 32) * 2;
                __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p1)));
                __m128i qs = _mm_loadu_si128((const __m128i *)(p1 + 2));
                __m256i lo = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(qs, m4)), v8);
                __m256i hi = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(qs, 4), m4)), v8);
                __m256i m0 = _mm256_madd_epi16(_mm256_permute2x128_si256(lo, lo, 0x00), _mm256_loadu_si256((const __m256i *)(xb + 0)));
                __m256i m1 = _mm256_madd_epi16(_mm256_permute2x128_si256(lo, lo, 0x11), _mm256_loadu_si256((const __m256i *)(xb + 16)));
                __m256i m2 = _mm256_madd_epi16(_mm256_permute2x128_si256(hi, hi, 0x00), _mm256_loadu_si256((const __m256i *)(xb + 32)));
                __m256i m3 = _mm256_madd_epi16(_mm256_permute2x128_si256(hi, hi, 0x11), _mm256_loadu_si256((const __m256i *)(xb + 48)));
                __m256i m = _mm256_add_epi32(_mm256_add_epi32(m0, m1), _mm256_add_epi32(m2, m3));
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m), dv, acc1);
            }
            off += 64;
            p += 36;
        }
        while (off < cols) {
            const int16_t *xb = xp + off * 2;
            __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p)));
            __m128i qs = _mm_loadu_si128((const __m128i *)(p + 2));
            __m256i lo = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(qs, m4)), v8);
            __m256i hi = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(qs, 4), m4)), v8);
            __m256i m0 = _mm256_madd_epi16(_mm256_permute2x128_si256(lo, lo, 0x00), _mm256_loadu_si256((const __m256i *)(xb + 0)));
            __m256i m1 = _mm256_madd_epi16(_mm256_permute2x128_si256(lo, lo, 0x11), _mm256_loadu_si256((const __m256i *)(xb + 16)));
            __m256i m2 = _mm256_madd_epi16(_mm256_permute2x128_si256(hi, hi, 0x00), _mm256_loadu_si256((const __m256i *)(xb + 32)));
            __m256i m3 = _mm256_madd_epi16(_mm256_permute2x128_si256(hi, hi, 0x11), _mm256_loadu_si256((const __m256i *)(xb + 48)));
            __m256i m = _mm256_add_epi32(_mm256_add_epi32(m0, m1), _mm256_add_epi32(m2, m3));
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m), dv, acc0);
            off += 32;
            p += 18;
        }
        {
            __m256 a = _mm256_add_ps(acc0, acc1);
            float sa = nx_hsum4(_mm256_castps256_ps128(a)) * s0;
            float sb = nx_hsum4(_mm256_extractf128_ps(a, 1)) * s1;
            float *NX_RESTRICT y0 = y + r;
            float *NX_RESTRICT y1 = y + y_stride + r;
            *y0 = accumulate ? (*y0 + sa) : sa;
            *y1 = accumulate ? (*y1 + sb) : sb;
        }
    }
}

NX_TARGET_AVX2 float nx_avx2_quant_row_dot(int type, const void *src, const float *NX_RESTRICT x, size_t n)
{
    const unsigned char *p = (const unsigned char *)src;
    switch (type) {
    case NX_TYPE_Q4_0: return nx_dot_q4_0_avx(p, x, n);
    case NX_TYPE_Q8_0: return nx_dot_q8_0_avx(p, x, n);
    case NX_TYPE_Q4_K: return nx_dot_q4_k_avx(p, x, n);
    case NX_TYPE_Q5_K: return nx_dot_q5_k_avx(p, x, n);
    default: return 0.0f;
    }
}

NX_TARGET_AVX2 void nx_avx2_quant_row_dot_multi(int type, const void *src, const float *NX_RESTRICT x, size_t n_tokens,
                                 size_t cols, float *NX_RESTRICT y, size_t y_stride)
{
    const unsigned char *p = (const unsigned char *)src;
    size_t t0 = 0;
    while (t0 < n_tokens) {
        size_t nt = n_tokens - t0;
        if (nt > 8) nt = 8;
        switch (type) {
        case NX_TYPE_Q4_0: nx_q4_0_many(p, x, cols, y, y_stride, t0, nt); break;
        case NX_TYPE_Q8_0: nx_q8_0_many(p, x, cols, y, y_stride, t0, nt); break;
        case NX_TYPE_Q4_K: nx_q4_k_many(p, x, cols, y, y_stride, t0, nt); break;
        case NX_TYPE_Q5_K: nx_q5_k_many(p, x, cols, y, y_stride, t0, nt); break;
        default: return;
        }
        t0 += nt;
    }
}

NX_TARGET_AVX2 void nx_avx2_quant_row_dot_multi_i16(int type, const void *src, const int16_t *NX_RESTRICT xq,
                                     const float *NX_RESTRICT sx, size_t n_tokens, size_t cols, float *NX_RESTRICT y,
                                     size_t y_stride, bool accumulate)
{
    const unsigned char *p = (const unsigned char *)src;
    size_t t0 = 0;
    while (t0 < n_tokens) {
        size_t nt = n_tokens - t0;
        if (nt > 8) nt = 8;
        switch (type) {
        case NX_TYPE_Q4_0:
            nx_q4_0_many_i16(p, xq, sx, cols, y, y_stride, t0, nt, accumulate);
            break;
        case NX_TYPE_Q8_0:
            nx_q8_0_many_i16(p, xq, sx, cols, y, y_stride, t0, nt, accumulate);
            break;
        case NX_TYPE_Q4_K:
            nx_q4_k_many_i16(p, xq, sx, cols, y, y_stride, t0, nt, accumulate);
            break;
        case NX_TYPE_Q5_K:
            nx_q5_k_many_i16(p, xq, sx, cols, y, y_stride, t0, nt, accumulate);
            break;
        default: return;
        }
        t0 += nt;
    }
}

NX_TARGET_AVX2 void nx_avx2_quant_rows_i16(int type, const void *src, const int16_t *NX_RESTRICT xq, float scale,
                            size_t n_rows, size_t cols, float *NX_RESTRICT y, bool accumulate)
{
    if (type != NX_TYPE_Q4_0 && type != NX_TYPE_Q8_0 &&
        type != NX_TYPE_Q4_K && type != NX_TYPE_Q5_K) {
        return;
    }
    {
        size_t block = (size_t)nx_type_block(type);
        size_t row_bytes = nx_type_size(type) * (cols / block);
        float sx_val = scale;
        const float *NX_RESTRICT sx = &sx_val;
        int tile = nx_config()->row_tile;
        const unsigned char *base = (const unsigned char *)src;
        if (tile == 1 && type == NX_TYPE_Q4_0) {
            nx_q4_0_rows_i16_seq(base, row_bytes, xq, scale, n_rows, cols, y, accumulate);
            return;
        }
        size_t r = 0;
        while (r < n_rows) {
            size_t left = n_rows - r;
            const unsigned char *p = base + r * row_bytes;
            float *NX_RESTRICT yp = y + r;
            if (tile >= 8 && left >= 8 && type == NX_TYPE_Q4_0) {
                nx_q4_0_rows_i16_8(p, row_bytes, xq, scale, cols, yp, accumulate);
                r += 8;
            } else if (tile >= 8 && left >= 8 && type == NX_TYPE_Q8_0) {
                nx_q8_0_rows_i16_8(p, row_bytes, xq, scale, cols, yp, accumulate);
                r += 8;
            } else if (tile >= 8 && left >= 8 && type == NX_TYPE_Q4_K) {
                nx_q4_k_rows_i16_8(p, row_bytes, xq, scale, cols, yp, accumulate);
                r += 8;
            } else if (tile >= 8 && left >= 8 && type == NX_TYPE_Q5_K) {
                nx_q5_k_rows_i16_8(p, row_bytes, xq, scale, cols, yp, accumulate);
                r += 8;
            } else if (tile >= 4 && left >= 4 && type == NX_TYPE_Q4_0) {
                nx_q4_0_rows_i16_4(p, row_bytes, xq, scale, cols, yp, accumulate);
                r += 4;
            } else if (tile >= 4 && left >= 4 && type == NX_TYPE_Q8_0) {
                nx_q8_0_rows_i16_4(p, row_bytes, xq, scale, cols, yp, accumulate);
                r += 4;
            } else if (tile >= 4 && left >= 4 && type == NX_TYPE_Q4_K) {
                nx_q4_k_rows_i16_4(p, row_bytes, xq, scale, cols, yp, accumulate);
                r += 4;
            } else if (tile >= 4 && left >= 4 && type == NX_TYPE_Q5_K) {
                nx_q5_k_rows_i16_4(p, row_bytes, xq, scale, cols, yp, accumulate);
                r += 4;
            } else {
                switch (type) {
                case NX_TYPE_Q4_0:
                    nx_q4_0_many_i16(p, xq, sx, cols, yp, 1, 0, 1, accumulate);
                    break;
                case NX_TYPE_Q8_0:
                    nx_q8_0_many_i16(p, xq, sx, cols, yp, 1, 0, 1, accumulate);
                    break;
                case NX_TYPE_Q4_K:
                    nx_q4_k_many_i16(p, xq, sx, cols, yp, 1, 0, 1, accumulate);
                    break;
                case NX_TYPE_Q5_K:
                    nx_q5_k_many_i16(p, xq, sx, cols, yp, 1, 0, 1, accumulate);
                    break;
                default: return;
                }
                r += 1;
            }
        }
    }
}

NX_TARGET_AVX2 void nx_avx2_quant_pairs_i16(int type, const void *src, const int16_t *NX_RESTRICT xp, size_t pair_stride,
                             const float *NX_RESTRICT sx, size_t n_pairs, size_t cols, float *NX_RESTRICT y,
                             size_t y_stride, bool accumulate)
{
    if (type != NX_TYPE_Q4_0) return;
    {
        const unsigned char *p = (const unsigned char *)src;
        size_t b0 = 0;
        while (b0 < n_pairs) {
            size_t chunk = n_pairs - b0;
            const int16_t *NX_RESTRICT xp_chunk;
            const float *NX_RESTRICT sx_chunk;
            float *NX_RESTRICT y_chunk;
            if (chunk > 16) chunk = 16;
            xp_chunk = xp + b0 * pair_stride;
            sx_chunk = sx + 2 * b0;
            y_chunk = y + 2 * b0 * y_stride;
            switch (chunk) {
            case 1:
                nx_q4_0_pairs_i16_1(p, xp_chunk, pair_stride, sx_chunk, cols, y_chunk,
                                    y_stride, accumulate);
                break;
            case 2:
                nx_q4_0_pairs_i16_2(p, xp_chunk, pair_stride, sx_chunk, cols, y_chunk,
                                    y_stride, accumulate);
                break;
            case 3:
                nx_q4_0_pairs_i16_3(p, xp_chunk, pair_stride, sx_chunk, cols, y_chunk,
                                    y_stride, accumulate);
                break;
            case 4:
                nx_q4_0_pairs_i16_4(p, xp_chunk, pair_stride, sx_chunk, cols, y_chunk,
                                    y_stride, accumulate);
                break;
            case 5:
                nx_q4_0_pairs_i16_5(p, xp_chunk, pair_stride, sx_chunk, cols, y_chunk,
                                    y_stride, accumulate);
                break;
            case 6:
                nx_q4_0_pairs_i16_6(p, xp_chunk, pair_stride, sx_chunk, cols, y_chunk,
                                    y_stride, accumulate);
                break;
            case 7:
                nx_q4_0_pairs_i16_7(p, xp_chunk, pair_stride, sx_chunk, cols, y_chunk,
                                    y_stride, accumulate);
                break;
            case 8:
                nx_q4_0_pairs_i16_8(p, xp_chunk, pair_stride, sx_chunk, cols, y_chunk,
                                    y_stride, accumulate);
                break;
            case 9:
                nx_q4_0_pairs_i16_9(p, xp_chunk, pair_stride, sx_chunk, cols, y_chunk,
                                    y_stride, accumulate);
                break;
            case 10:
                nx_q4_0_pairs_i16_10(p, xp_chunk, pair_stride, sx_chunk, cols, y_chunk,
                                     y_stride, accumulate);
                break;
            case 11:
                nx_q4_0_pairs_i16_11(p, xp_chunk, pair_stride, sx_chunk, cols, y_chunk,
                                     y_stride, accumulate);
                break;
            case 12:
                nx_q4_0_pairs_i16_12(p, xp_chunk, pair_stride, sx_chunk, cols, y_chunk,
                                     y_stride, accumulate);
                break;
            case 13:
                nx_q4_0_pairs_i16_13(p, xp_chunk, pair_stride, sx_chunk, cols, y_chunk,
                                     y_stride, accumulate);
                break;
            case 14:
                nx_q4_0_pairs_i16_14(p, xp_chunk, pair_stride, sx_chunk, cols, y_chunk,
                                     y_stride, accumulate);
                break;
            case 15:
                nx_q4_0_pairs_i16_15(p, xp_chunk, pair_stride, sx_chunk, cols, y_chunk,
                                     y_stride, accumulate);
                break;
            default:
                nx_q4_0_pairs_i16_16(p, xp_chunk, pair_stride, sx_chunk, cols, y_chunk,
                                     y_stride, accumulate);
                break;
            }
            b0 += chunk;
        }
    }
}

NX_TARGET_AVX2 bool nx_avx2_quant_pairs_rows_i16(int type, const void *src, size_t row_bytes,
                                  const int16_t *NX_RESTRICT xp, size_t pair_stride, const float *NX_RESTRICT sx,
                                  size_t n_rows, size_t cols, float *NX_RESTRICT y, size_t y_stride,
                                  bool accumulate)
{
    if (type != NX_TYPE_Q4_0) return false;
    {
        const unsigned char *base = (const unsigned char *)src;
        int tile = nx_config()->pair_row_tile;
        if (tile == 1) {
            nx_q4_0_pairs_i16_1_seq(base, row_bytes, xp, sx, n_rows, cols, y, y_stride, accumulate);
            return true;
        }
        size_t r = 0;
        if (tile >= 8) {
            while (r + 8 <= n_rows) {
                nx_q4_0_pairs_rows_i16_8(base + r * row_bytes, row_bytes, xp, pair_stride,
                                         sx, cols, y + r, y_stride, accumulate);
                r += 8;
            }
        }
        while (tile >= 4 && r + 4 <= n_rows) {
            nx_q4_0_pairs_rows_i16_4(base + r * row_bytes, row_bytes, xp, pair_stride,
                                     sx, cols, y + r, y_stride, accumulate);
            r += 4;
        }
        while (r < n_rows) {
            nx_q4_0_pairs_i16_1(base + r * row_bytes, xp, pair_stride, sx, cols,
                                y + r, y_stride, accumulate);
            r += 1;
        }
        return true;
    }
}

NX_TARGET_AVX2 static inline float nx_f16_to_f32_fast(uint16_t h)
{
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}

NX_TARGET_AVX2 static inline float nx_hmax_ps_q(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_max_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_max_ps(s, sh);
    __m128 sh2 = _mm_movehl_ps(sh, s);
    return _mm_cvtss_f32(_mm_max_ss(s, sh2));
}

NX_TARGET_AVX2 static inline int32_t nx_hsum_i32_128(__m128i v)
{
    __m128i hi64 = _mm_unpackhi_epi64(v, v);
    __m128i s2 = _mm_add_epi32(v, hi64);
    __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 1));
    return _mm_cvtsi128_si32(s1);
}

NX_TARGET_AVX2 static inline int32_t nx_hsum_i32_256(__m256i v)
{
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    return nx_hsum_i32_128(_mm_add_epi32(lo, hi));
}

NX_TARGET_AVX2 static inline __m128i nx_unpack_k4_sm(
    const uint8_t *NX_RESTRICT scales, uint32_t *sc_lo_out, uint32_t *sc_hi_out)
{
    uint32_t u0, u1, u2;
    memcpy(&u0, scales + 0, 4);
    memcpy(&u1, scales + 4, 4);
    memcpy(&u2, scales + 8, 4);
    *sc_lo_out = u0 & 0x3f3f3f3fu;
    *sc_hi_out = (u2 & 0x0f0f0f0fu) | ((u0 >> 2) & 0x30303030u);
    {
        uint32_t m_lo = u1 & 0x3f3f3f3fu;
        uint32_t m_hi = ((u2 >> 4) & 0x0f0f0f0fu) | ((u1 >> 2) & 0x30303030u);
        return _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, (int)m_hi, (int)m_lo));
    }
}

NX_TARGET_AVX2 void nx_avx2_quantize_q8_k(const float *NX_RESTRICT src,
                                          nx_block_q8_k_act *NX_RESTRICT dst, size_t n)
{
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i cmin = _mm256_set1_epi16(-127);
    const __m256i cmax = _mm256_set1_epi16(127);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const size_t nsb = n / NX_QK_K;
    size_t sb;

    for (sb = 0; sb < nsb; sb++) {
        const float *NX_RESTRICT s = src + sb * NX_QK_K;
        nx_block_q8_k_act *NX_RESTRICT b = dst + sb;
        __m256 vmax0 = _mm256_setzero_ps();
        __m256 vmax1 = _mm256_setzero_ps();
        __m256 vmax2 = _mm256_setzero_ps();
        __m256 vmax3 = _mm256_setzero_ps();
        size_t j;
        for (j = 0; j < 256; j += 32) {
            vmax0 = _mm256_max_ps(vmax0, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(s + j)));
            vmax1 = _mm256_max_ps(vmax1, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(s + j + 8)));
            vmax2 = _mm256_max_ps(vmax2, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(s + j + 16)));
            vmax3 = _mm256_max_ps(vmax3, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(s + j + 24)));
        }
        {
            __m256 vm = _mm256_max_ps(_mm256_max_ps(vmax0, vmax1), _mm256_max_ps(vmax2, vmax3));
            float amax = nx_hmax_ps_q(vm);
            float d = (amax > 1e-8f) ? (amax / 127.0f) : 0.0f;
            float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            __m256 vinv = _mm256_set1_ps(inv);
            b->d = d;
            b->_pad[0] = 0.0f;
            b->_pad[1] = 0.0f;
            b->_pad[2] = 0.0f;
            for (j = 0; j < 8; j++) {
                const float *NX_RESTRICT sj = s + j * 32;
                __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sj + 0), vinv));
                __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sj + 8), vinv));
                __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sj + 16), vinv));
                __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sj + 24), vinv));
                __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
                p01 = _mm256_min_epi16(_mm256_max_epi16(p01, cmin), cmax);
                p23 = _mm256_min_epi16(_mm256_max_epi16(p23, cmin), cmax);
                {
                    __m256i q8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
                    __m256i s32 = _mm256_madd_epi16(_mm256_add_epi16(p01, p23), ones16);
                    _mm256_storeu_si256((__m256i *)(b->qs + j * 32), q8);
                    b->bsums[j] = (int16_t)nx_hsum_i32_256(s32);
                }
            }
        }
    }
}

NX_TARGET_AVX2 static inline void nx_avx2_quantize_q8_0_one(
    const float *NX_RESTRICT s, nx_block_q8_0_act *NX_RESTRICT b,
    __m256 sign_mask, __m256i cmin, __m256i cmax, __m256i ones16)
{
    __m256 f0 = _mm256_loadu_ps(s + 0);
    __m256 f1 = _mm256_loadu_ps(s + 8);
    __m256 f2 = _mm256_loadu_ps(s + 16);
    __m256 f3 = _mm256_loadu_ps(s + 24);
    __m256 vm = _mm256_max_ps(
        _mm256_max_ps(_mm256_andnot_ps(sign_mask, f0), _mm256_andnot_ps(sign_mask, f1)),
        _mm256_max_ps(_mm256_andnot_ps(sign_mask, f2), _mm256_andnot_ps(sign_mask, f3)));
    float amax = nx_hmax_ps_q(vm);
    float d = (amax > 1e-8f) ? (amax / 127.0f) : 0.0f;
    float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    __m256 vinv = _mm256_set1_ps(inv);
    __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(f0, vinv));
    __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(f1, vinv));
    __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(f2, vinv));
    __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(f3, vinv));
    __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
    __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
    p01 = _mm256_min_epi16(_mm256_max_epi16(p01, cmin), cmax);
    p23 = _mm256_min_epi16(_mm256_max_epi16(p23, cmin), cmax);
    {
        __m256i q8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        int32_t bsum = nx_hsum_i32_256(_mm256_madd_epi16(_mm256_add_epi16(p01, p23), ones16));
        _mm256_storeu_si256((__m256i *)b->qs, q8);
        b->d = d;
        b->d_sum8 = 8.0f * d * (float)bsum;
    }
}

NX_TARGET_AVX2 void nx_avx2_quantize_q8_0_padded(const float *NX_RESTRICT src, size_t native_n,
                                                 size_t padded_n,
                                                 nx_block_q8_0_act *NX_RESTRICT dst)
{
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i cmin = _mm256_set1_epi16(-127);
    const __m256i cmax = _mm256_set1_epi16(127);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const size_t full_blocks = native_n / NX_QK4_0;
    const size_t total_blocks = padded_n / NX_QK4_0;
    size_t bi;

    for (bi = 0; bi < full_blocks; bi++) {
        nx_avx2_quantize_q8_0_one(src + bi * NX_QK4_0, dst + bi, sign_mask, cmin, cmax, ones16);
    }
    if (bi < total_blocks) {
        const size_t rem = native_n - full_blocks * NX_QK4_0;
        if (rem > 0) {
            float tail[NX_QK4_0];
            memcpy(tail, src + full_blocks * NX_QK4_0, rem * sizeof(float));
            memset(tail + rem, 0, (NX_QK4_0 - rem) * sizeof(float));
            nx_avx2_quantize_q8_0_one(tail, dst + bi, sign_mask, cmin, cmax, ones16);
            bi += 1;
        }
        while (bi < total_blocks) {
            memset(dst + bi, 0, sizeof(nx_block_q8_0_act));
            bi += 1;
        }
    }
}

#define NX_Q4_K_SUBBLOCK_PAIR_Q8(qs_ptr, x_ptr, sc0, sc1, m4, sumi)                         \
    do {                                                                                     \
        __m256i _qb = _mm256_loadu_si256((const __m256i *)(qs_ptr));                         \
        __m256i _lo = _mm256_and_si256(_qb, (m4));                                           \
        __m256i _hi = _mm256_and_si256(_mm256_srli_epi16(_qb, 4), (m4));                     \
        __m256i _p0 = _mm256_maddubs_epi16(_lo, _mm256_loadu_si256((const __m256i *)(x_ptr))); \
        __m256i _p1 = _mm256_maddubs_epi16(_hi, _mm256_loadu_si256((const __m256i *)((x_ptr) + 32))); \
        (sumi) = _mm256_add_epi32((sumi), _mm256_madd_epi16(_p0, _mm256_set1_epi16((int16_t)(sc0)))); \
        (sumi) = _mm256_add_epi32((sumi), _mm256_madd_epi16(_p1, _mm256_set1_epi16((int16_t)(sc1)))); \
    } while (0)

#define NX_Q4_K_ROWS_Q8(R)                                                                   \
    NX_TARGET_AVX2 static void nx_q4_k_rows_q8_##R(                                          \
        const unsigned char *NX_RESTRICT src, size_t row_bytes,                              \
        const nx_block_q8_k_act *NX_RESTRICT xq, size_t cols,                                \
        float *NX_RESTRICT y, const float *NX_RESTRICT bias, bool accumulate)                \
    {                                                                                        \
        const __m256i m4 = _mm256_set1_epi8(0x0F);                                           \
        __m256 acc[R];                                                                       \
        float min_acc[R];                                                                    \
        size_t r;                                                                            \
        for (r = 0; r < (R); r++) {                                                          \
            acc[r] = _mm256_setzero_ps();                                                    \
            min_acc[r] = 0.0f;                                                               \
        }                                                                                    \
        {                                                                                    \
            const size_t nsb = cols / NX_QK_K;                                               \
            const unsigned char *p = src;                                                    \
            size_t sb;                                                                       \
            for (sb = 0; sb < nsb; sb++, p += 144) {                                         \
                const nx_block_q8_k_act *NX_RESTRICT xb = xq + sb;                           \
                const float dx = xb->d;                                                      \
                const __m128i bsums16 = _mm_loadu_si128((const __m128i *)xb->bsums);         \
                const int8_t *NX_RESTRICT xqs = xb->qs;                                      \
                for (r = 0; r < (R); r++) {                                                  \
                    const unsigned char *NX_RESTRICT q = p + r * row_bytes;                  \
                    float dw = nx_f16_to_f32_fast(nx_load_u16(q));                           \
                    float dmin = nx_f16_to_f32_fast(nx_load_u16(q + 2));                     \
                    uint32_t sc_lo, sc_hi;                                                   \
                    __m128i mins16 = nx_unpack_k4_sm(q + 4, &sc_lo, &sc_hi);                 \
                    int32_t min_dot = nx_hsum_i32_128(_mm_madd_epi16(mins16, bsums16));      \
                    min_acc[r] += (dmin * dx) * (float)min_dot;                              \
                    {                                                                        \
                        const unsigned char *NX_RESTRICT qs = q + 16;                        \
                        __m256i sumi = _mm256_setzero_si256();                               \
                        NX_Q4_K_SUBBLOCK_PAIR_Q8(qs + 0,  xqs + 0,   sc_lo & 0xFF,         (sc_lo >> 8) & 0xFF,  m4, sumi); \
                        NX_Q4_K_SUBBLOCK_PAIR_Q8(qs + 32, xqs + 64,  (sc_lo >> 16) & 0xFF, (sc_lo >> 24) & 0xFF, m4, sumi); \
                        NX_Q4_K_SUBBLOCK_PAIR_Q8(qs + 64, xqs + 128, sc_hi & 0xFF,         (sc_hi >> 8) & 0xFF,  m4, sumi); \
                        NX_Q4_K_SUBBLOCK_PAIR_Q8(qs + 96, xqs + 192, (sc_hi >> 16) & 0xFF, (sc_hi >> 24) & 0xFF, m4, sumi); \
                        acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi),                   \
                                                 _mm256_set1_ps(dw * dx), acc[r]);           \
                    }                                                                        \
                }                                                                            \
            }                                                                                \
        }                                                                                    \
        for (r = 0; r < (R); r++) {                                                          \
            float v = (nx_hsum_ps(acc[r]) - min_acc[r]) + (bias ? bias[r] : 0.0f);           \
            y[r] = accumulate ? (y[r] + v) : v;                                              \
        }                                                                                    \
    }

NX_Q4_K_ROWS_Q8(4)
NX_Q4_K_ROWS_Q8(8)

NX_TARGET_AVX2 static void nx_q4_k_rows_q8_seq(
    const unsigned char *NX_RESTRICT base, size_t row_bytes,
    const nx_block_q8_k_act *NX_RESTRICT xq, size_t n_rows, size_t cols,
    float *NX_RESTRICT y, const float *NX_RESTRICT bias, bool accumulate)
{
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const size_t nsb = cols / NX_QK_K;
    size_t r;
    for (r = 0; r < n_rows; r++) {
        const unsigned char *p = base + r * row_bytes;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        float min_acc = 0.0f;
        size_t sb;
        for (sb = 0; sb < nsb; sb++, p += 144) {
            _mm_prefetch((const char *)(p + 288), _MM_HINT_T0);
            _mm_prefetch((const char *)(p + 352), _MM_HINT_T0);
            {
                const nx_block_q8_k_act *NX_RESTRICT xb = xq + sb;
                const float dx = xb->d;
                const __m128i bsums16 = _mm_loadu_si128((const __m128i *)xb->bsums);
                const int8_t *NX_RESTRICT xqs = xb->qs;
                float dw = nx_f16_to_f32_fast(nx_load_u16(p));
                float dmin = nx_f16_to_f32_fast(nx_load_u16(p + 2));
                uint32_t sc_lo, sc_hi;
                __m128i mins16 = nx_unpack_k4_sm(p + 4, &sc_lo, &sc_hi);
                int32_t min_dot = nx_hsum_i32_128(_mm_madd_epi16(mins16, bsums16));
                min_acc += (dmin * dx) * (float)min_dot;
                {
                    const unsigned char *NX_RESTRICT qs = p + 16;
                    __m256 vd = _mm256_set1_ps(dw * dx);
                    __m256i sumi0 = _mm256_setzero_si256();
                    __m256i sumi1 = _mm256_setzero_si256();
                    NX_Q4_K_SUBBLOCK_PAIR_Q8(qs + 0,  xqs + 0,   sc_lo & 0xFF,         (sc_lo >> 8) & 0xFF,  m4, sumi0);
                    NX_Q4_K_SUBBLOCK_PAIR_Q8(qs + 32, xqs + 64,  (sc_lo >> 16) & 0xFF, (sc_lo >> 24) & 0xFF, m4, sumi0);
                    NX_Q4_K_SUBBLOCK_PAIR_Q8(qs + 64, xqs + 128, sc_hi & 0xFF,         (sc_hi >> 8) & 0xFF,  m4, sumi1);
                    NX_Q4_K_SUBBLOCK_PAIR_Q8(qs + 96, xqs + 192, (sc_hi >> 16) & 0xFF, (sc_hi >> 24) & 0xFF, m4, sumi1);
                    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi0), vd, acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi1), vd, acc1);
                }
            }
        }
        {
            float v = (nx_hsum_ps(_mm256_add_ps(acc0, acc1)) - min_acc) + (bias ? bias[r] : 0.0f);
            y[r] = accumulate ? (y[r] + v) : v;
        }
    }
}

#define NX_Q5_K_SUBBLOCK_PAIR_Q8(qs_ptr, qhb, sh0, sh1, x_ptr, sc0, sc1, m4, ones_b, sumi)  \
    do {                                                                                     \
        __m256i _qb = _mm256_loadu_si256((const __m256i *)(qs_ptr));                         \
        __m256i _b0 = _mm256_and_si256(((sh0) == 0) ? (qhb) : _mm256_srli_epi16((qhb), (sh0)), (ones_b)); \
        __m256i _b1 = _mm256_and_si256(_mm256_srli_epi16((qhb), (sh1)), (ones_b));           \
        __m256i _lo = _mm256_or_si256(_mm256_and_si256(_qb, (m4)), _mm256_slli_epi16(_b0, 4)); \
        __m256i _hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(_qb, 4), (m4)),     \
                                      _mm256_slli_epi16(_b1, 4));                            \
        __m256i _p0 = _mm256_maddubs_epi16(_lo, _mm256_loadu_si256((const __m256i *)(x_ptr))); \
        __m256i _p1 = _mm256_maddubs_epi16(_hi, _mm256_loadu_si256((const __m256i *)((x_ptr) + 32))); \
        (sumi) = _mm256_add_epi32((sumi), _mm256_madd_epi16(_p0, _mm256_set1_epi16((int16_t)(sc0)))); \
        (sumi) = _mm256_add_epi32((sumi), _mm256_madd_epi16(_p1, _mm256_set1_epi16((int16_t)(sc1)))); \
    } while (0)

#define NX_Q5_K_ROWS_Q8(R)                                                                   \
    NX_TARGET_AVX2 static void nx_q5_k_rows_q8_##R(                                          \
        const unsigned char *NX_RESTRICT src, size_t row_bytes,                              \
        const nx_block_q8_k_act *NX_RESTRICT xq, size_t cols,                                \
        float *NX_RESTRICT y, const float *NX_RESTRICT bias, bool accumulate)                \
    {                                                                                        \
        const __m256i m4 = _mm256_set1_epi8(0x0F);                                           \
        const __m256i ones_b = _mm256_set1_epi16(0x0101);                                    \
        __m256 acc[R];                                                                       \
        float min_acc[R];                                                                    \
        size_t r;                                                                            \
        for (r = 0; r < (R); r++) {                                                          \
            acc[r] = _mm256_setzero_ps();                                                    \
            min_acc[r] = 0.0f;                                                               \
        }                                                                                    \
        {                                                                                    \
            const size_t nsb = cols / NX_QK_K;                                               \
            const unsigned char *p = src;                                                    \
            size_t sb;                                                                       \
            for (sb = 0; sb < nsb; sb++, p += 176) {                                         \
                const nx_block_q8_k_act *NX_RESTRICT xb = xq + sb;                           \
                const float dx = xb->d;                                                      \
                const __m128i bsums16 = _mm_loadu_si128((const __m128i *)xb->bsums);         \
                const int8_t *NX_RESTRICT xqs = xb->qs;                                      \
                for (r = 0; r < (R); r++) {                                                  \
                    const unsigned char *NX_RESTRICT q = p + r * row_bytes;                  \
                    float dw = nx_f16_to_f32_fast(nx_load_u16(q));                           \
                    float dmin = nx_f16_to_f32_fast(nx_load_u16(q + 2));                     \
                    uint32_t sc_lo, sc_hi;                                                   \
                    __m128i mins16 = nx_unpack_k4_sm(q + 4, &sc_lo, &sc_hi);                 \
                    int32_t min_dot = nx_hsum_i32_128(_mm_madd_epi16(mins16, bsums16));      \
                    min_acc[r] += (dmin * dx) * (float)min_dot;                              \
                    {                                                                        \
                        __m256i qhb = _mm256_loadu_si256((const __m256i *)(q + 16));         \
                        const unsigned char *NX_RESTRICT qs = q + 48;                        \
                        __m256i sumi = _mm256_setzero_si256();                               \
                        NX_Q5_K_SUBBLOCK_PAIR_Q8(qs + 0,  qhb, 0, 1, xqs + 0,   sc_lo & 0xFF,         (sc_lo >> 8) & 0xFF,  m4, ones_b, sumi); \
                        NX_Q5_K_SUBBLOCK_PAIR_Q8(qs + 32, qhb, 2, 3, xqs + 64,  (sc_lo >> 16) & 0xFF, (sc_lo >> 24) & 0xFF, m4, ones_b, sumi); \
                        NX_Q5_K_SUBBLOCK_PAIR_Q8(qs + 64, qhb, 4, 5, xqs + 128, sc_hi & 0xFF,         (sc_hi >> 8) & 0xFF,  m4, ones_b, sumi); \
                        NX_Q5_K_SUBBLOCK_PAIR_Q8(qs + 96, qhb, 6, 7, xqs + 192, (sc_hi >> 16) & 0xFF, (sc_hi >> 24) & 0xFF, m4, ones_b, sumi); \
                        acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi),                   \
                                                 _mm256_set1_ps(dw * dx), acc[r]);           \
                    }                                                                        \
                }                                                                            \
            }                                                                                \
        }                                                                                    \
        for (r = 0; r < (R); r++) {                                                          \
            float v = (nx_hsum_ps(acc[r]) - min_acc[r]) + (bias ? bias[r] : 0.0f);           \
            y[r] = accumulate ? (y[r] + v) : v;                                              \
        }                                                                                    \
    }

NX_Q5_K_ROWS_Q8(4)
NX_Q5_K_ROWS_Q8(8)

NX_TARGET_AVX2 static void nx_q5_k_rows_q8_seq(
    const unsigned char *NX_RESTRICT base, size_t row_bytes,
    const nx_block_q8_k_act *NX_RESTRICT xq, size_t n_rows, size_t cols,
    float *NX_RESTRICT y, const float *NX_RESTRICT bias, bool accumulate)
{
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones_b = _mm256_set1_epi16(0x0101);
    const size_t nsb = cols / NX_QK_K;
    size_t r;
    for (r = 0; r < n_rows; r++) {
        const unsigned char *p = base + r * row_bytes;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        float min_acc = 0.0f;
        size_t sb;
        for (sb = 0; sb < nsb; sb++, p += 176) {
            _mm_prefetch((const char *)(p + 352), _MM_HINT_T0);
            _mm_prefetch((const char *)(p + 416), _MM_HINT_T0);
            {
                const nx_block_q8_k_act *NX_RESTRICT xb = xq + sb;
                const float dx = xb->d;
                const __m128i bsums16 = _mm_loadu_si128((const __m128i *)xb->bsums);
                const int8_t *NX_RESTRICT xqs = xb->qs;
                float dw = nx_f16_to_f32_fast(nx_load_u16(p));
                float dmin = nx_f16_to_f32_fast(nx_load_u16(p + 2));
                uint32_t sc_lo, sc_hi;
                __m128i mins16 = nx_unpack_k4_sm(p + 4, &sc_lo, &sc_hi);
                int32_t min_dot = nx_hsum_i32_128(_mm_madd_epi16(mins16, bsums16));
                min_acc += (dmin * dx) * (float)min_dot;
                {
                    __m256i qhb = _mm256_loadu_si256((const __m256i *)(p + 16));
                    const unsigned char *NX_RESTRICT qs = p + 48;
                    __m256 vd = _mm256_set1_ps(dw * dx);
                    __m256i sumi0 = _mm256_setzero_si256();
                    __m256i sumi1 = _mm256_setzero_si256();
                    NX_Q5_K_SUBBLOCK_PAIR_Q8(qs + 0,  qhb, 0, 1, xqs + 0,   sc_lo & 0xFF,         (sc_lo >> 8) & 0xFF,  m4, ones_b, sumi0);
                    NX_Q5_K_SUBBLOCK_PAIR_Q8(qs + 32, qhb, 2, 3, xqs + 64,  (sc_lo >> 16) & 0xFF, (sc_lo >> 24) & 0xFF, m4, ones_b, sumi0);
                    NX_Q5_K_SUBBLOCK_PAIR_Q8(qs + 64, qhb, 4, 5, xqs + 128, sc_hi & 0xFF,         (sc_hi >> 8) & 0xFF,  m4, ones_b, sumi1);
                    NX_Q5_K_SUBBLOCK_PAIR_Q8(qs + 96, qhb, 6, 7, xqs + 192, (sc_hi >> 16) & 0xFF, (sc_hi >> 24) & 0xFF, m4, ones_b, sumi1);
                    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi0), vd, acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi1), vd, acc1);
                }
            }
        }
        {
            float v = (nx_hsum_ps(_mm256_add_ps(acc0, acc1)) - min_acc) + (bias ? bias[r] : 0.0f);
            y[r] = accumulate ? (y[r] + v) : v;
        }
    }
}

#define NX_Q4_0_ROWS_Q8(R)                                                                   \
    NX_TARGET_AVX2 static void nx_q4_0_rows_q8_##R(                                          \
        const unsigned char *NX_RESTRICT src, size_t row_bytes,                              \
        const nx_block_q8_0_act *NX_RESTRICT xq, size_t cols,                                \
        float *NX_RESTRICT y, const float *NX_RESTRICT bias, bool accumulate)                \
    {                                                                                        \
        const __m256i m4 = _mm256_set1_epi8(0x0F);                                           \
        const __m256i ones16 = _mm256_set1_epi16(1);                                         \
        __m256 acc[R];                                                                       \
        float min_acc[R];                                                                    \
        size_t r;                                                                            \
        for (r = 0; r < (R); r++) {                                                          \
            acc[r] = _mm256_setzero_ps();                                                    \
            min_acc[r] = 0.0f;                                                               \
        }                                                                                    \
        {                                                                                    \
            const size_t nb = cols / NX_QK4_0;                                               \
            const unsigned char *p = src;                                                    \
            size_t bi;                                                                       \
            for (bi = 0; bi < nb; bi++, p += 18) {                                           \
                const nx_block_q8_0_act *NX_RESTRICT xb = xq + bi;                           \
                const __m256i x32 = _mm256_loadu_si256((const __m256i *)xb->qs);             \
                const float dx = xb->d;                                                      \
                const float dsum8 = xb->d_sum8;                                              \
                for (r = 0; r < (R); r++) {                                                  \
                    const unsigned char *NX_RESTRICT q = p + r * row_bytes;                  \
                    float dw = nx_f16_to_f32_fast(nx_load_u16(q));                           \
                    __m128i qs = _mm_loadu_si128((const __m128i *)(q + 2));                  \
                    __m256i q32 = _mm256_and_si256(                                          \
                        _mm256_set_m128i(_mm_srli_epi16(qs, 4), qs), m4);                    \
                    __m256i i32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q32, x32), ones16); \
                    acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i32),                        \
                                             _mm256_set1_ps(dw * dx), acc[r]);               \
                    min_acc[r] += dw * dsum8;                                                \
                }                                                                            \
            }                                                                                \
        }                                                                                    \
        for (r = 0; r < (R); r++) {                                                          \
            float v = (nx_hsum_ps(acc[r]) - min_acc[r]) + (bias ? bias[r] : 0.0f);           \
            y[r] = accumulate ? (y[r] + v) : v;                                              \
        }                                                                                    \
    }

NX_Q4_0_ROWS_Q8(4)
NX_Q4_0_ROWS_Q8(8)

NX_TARGET_AVX2 static void nx_q4_0_rows_q8_seq(
    const unsigned char *NX_RESTRICT base, size_t row_bytes,
    const nx_block_q8_0_act *NX_RESTRICT xq, size_t n_rows, size_t cols,
    float *NX_RESTRICT y, const float *NX_RESTRICT bias, bool accumulate)
{
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const size_t nb = cols / NX_QK4_0;
    size_t r;
    for (r = 0; r < n_rows; r++) {
        const unsigned char *p = base + r * row_bytes;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        float min_acc = 0.0f;
        size_t bi = 0;
        while (bi + 2 <= nb) {
            _mm_prefetch((const char *)(p + 360), _MM_HINT_T0);
            _mm_prefetch((const char *)(p + 424), _MM_HINT_T0);
            {
                const nx_block_q8_0_act *NX_RESTRICT xb = xq + bi;
                float dw = nx_f16_to_f32_fast(nx_load_u16(p));
                __m128i qs = _mm_loadu_si128((const __m128i *)(p + 2));
                __m256i q32 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(qs, 4), qs), m4);
                __m256i i32 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q32, _mm256_loadu_si256((const __m256i *)xb->qs)), ones16);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i32), _mm256_set1_ps(dw * xb->d), acc0);
                min_acc += dw * xb->d_sum8;
            }
            {
                const unsigned char *p1 = p + 18;
                const nx_block_q8_0_act *NX_RESTRICT xb = xq + bi + 1;
                float dw = nx_f16_to_f32_fast(nx_load_u16(p1));
                __m128i qs = _mm_loadu_si128((const __m128i *)(p1 + 2));
                __m256i q32 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(qs, 4), qs), m4);
                __m256i i32 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q32, _mm256_loadu_si256((const __m256i *)xb->qs)), ones16);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i32), _mm256_set1_ps(dw * xb->d), acc1);
                min_acc += dw * xb->d_sum8;
            }
            bi += 2;
            p += 36;
        }
        while (bi < nb) {
            const nx_block_q8_0_act *NX_RESTRICT xb = xq + bi;
            float dw = nx_f16_to_f32_fast(nx_load_u16(p));
            __m128i qs = _mm_loadu_si128((const __m128i *)(p + 2));
            __m256i q32 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(qs, 4), qs), m4);
            __m256i i32 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q32, _mm256_loadu_si256((const __m256i *)xb->qs)), ones16);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i32), _mm256_set1_ps(dw * xb->d), acc0);
            min_acc += dw * xb->d_sum8;
            bi += 1;
            p += 18;
        }
        {
            float v = (nx_hsum_ps(_mm256_add_ps(acc0, acc1)) - min_acc) + (bias ? bias[r] : 0.0f);
            y[r] = accumulate ? (y[r] + v) : v;
        }
    }
}

#define NX_Q8_0_ROWS_Q8(R)                                                                   \
    NX_TARGET_AVX2 static void nx_q8_0_rows_q8_##R(                                          \
        const unsigned char *NX_RESTRICT src, size_t row_bytes,                              \
        const nx_block_q8_0_act *NX_RESTRICT xq, size_t cols,                                \
        float *NX_RESTRICT y, const float *NX_RESTRICT bias, bool accumulate)                \
    {                                                                                        \
        const __m256i ones16 = _mm256_set1_epi16(1);                                         \
        __m256 acc[R];                                                                       \
        size_t r;                                                                            \
        for (r = 0; r < (R); r++) acc[r] = _mm256_setzero_ps();                              \
        {                                                                                    \
            const size_t nb = cols / NX_QK8_0;                                               \
            const unsigned char *p = src;                                                    \
            size_t bi;                                                                       \
            for (bi = 0; bi < nb; bi++, p += 34) {                                           \
                const nx_block_q8_0_act *NX_RESTRICT xb = xq + bi;                           \
                const __m256i x32 = _mm256_loadu_si256((const __m256i *)xb->qs);             \
                const float dx = xb->d;                                                      \
                for (r = 0; r < (R); r++) {                                                  \
                    const unsigned char *NX_RESTRICT q = p + r * row_bytes;                  \
                    float dw = nx_f16_to_f32_fast(nx_load_u16(q));                           \
                    __m256i w32 = _mm256_loadu_si256((const __m256i *)(q + 2));              \
                    __m256i aw = _mm256_sign_epi8(w32, w32);                                 \
                    __m256i sx = _mm256_sign_epi8(x32, w32);                                 \
                    __m256i i32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);   \
                    acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i32),                        \
                                             _mm256_set1_ps(dw * dx), acc[r]);               \
                }                                                                            \
            }                                                                                \
        }                                                                                    \
        for (r = 0; r < (R); r++) {                                                          \
            float v = nx_hsum_ps(acc[r]) + (bias ? bias[r] : 0.0f);                          \
            y[r] = accumulate ? (y[r] + v) : v;                                              \
        }                                                                                    \
    }

NX_Q8_0_ROWS_Q8(4)
NX_Q8_0_ROWS_Q8(8)

NX_TARGET_AVX2 static void nx_q8_0_rows_q8_seq(
    const unsigned char *NX_RESTRICT base, size_t row_bytes,
    const nx_block_q8_0_act *NX_RESTRICT xq, size_t n_rows, size_t cols,
    float *NX_RESTRICT y, const float *NX_RESTRICT bias, bool accumulate)
{
    const __m256i ones16 = _mm256_set1_epi16(1);
    const size_t nb = cols / NX_QK8_0;
    size_t r;
    for (r = 0; r < n_rows; r++) {
        const unsigned char *p = base + r * row_bytes;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        size_t bi = 0;
        while (bi + 2 <= nb) {
            _mm_prefetch((const char *)(p + 340), _MM_HINT_T0);
            _mm_prefetch((const char *)(p + 404), _MM_HINT_T0);
            {
                const nx_block_q8_0_act *NX_RESTRICT xb = xq + bi;
                float dw = nx_f16_to_f32_fast(nx_load_u16(p));
                __m256i w32 = _mm256_loadu_si256((const __m256i *)(p + 2));
                __m256i aw = _mm256_sign_epi8(w32, w32);
                __m256i sx = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)xb->qs), w32);
                __m256i i32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i32), _mm256_set1_ps(dw * xb->d), acc0);
            }
            {
                const unsigned char *p1 = p + 34;
                const nx_block_q8_0_act *NX_RESTRICT xb = xq + bi + 1;
                float dw = nx_f16_to_f32_fast(nx_load_u16(p1));
                __m256i w32 = _mm256_loadu_si256((const __m256i *)(p1 + 2));
                __m256i aw = _mm256_sign_epi8(w32, w32);
                __m256i sx = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)xb->qs), w32);
                __m256i i32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i32), _mm256_set1_ps(dw * xb->d), acc1);
            }
            bi += 2;
            p += 68;
        }
        while (bi < nb) {
            const nx_block_q8_0_act *NX_RESTRICT xb = xq + bi;
            float dw = nx_f16_to_f32_fast(nx_load_u16(p));
            __m256i w32 = _mm256_loadu_si256((const __m256i *)(p + 2));
            __m256i aw = _mm256_sign_epi8(w32, w32);
            __m256i sx = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)xb->qs), w32);
            __m256i i32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i32), _mm256_set1_ps(dw * xb->d), acc0);
            bi += 1;
            p += 34;
        }
        {
            float v = nx_hsum_ps(_mm256_add_ps(acc0, acc1)) + (bias ? bias[r] : 0.0f);
            y[r] = accumulate ? (y[r] + v) : v;
        }
    }
}

NX_TARGET_AVX2 static void nx_q4_k_gemm_q8_r4_t2(
    const unsigned char *NX_RESTRICT src, size_t row_bytes,
    const nx_block_q8_k_act *NX_RESTRICT x0, const nx_block_q8_k_act *NX_RESTRICT x1,
    size_t cols, float *NX_RESTRICT y0, float *NX_RESTRICT y1,
    const float *NX_RESTRICT bias, bool accumulate)
{
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 acc0[4], acc1[4];
    float min0[4], min1[4];
    size_t r;
    for (r = 0; r < 4; r++) {
        acc0[r] = _mm256_setzero_ps();
        acc1[r] = _mm256_setzero_ps();
        min0[r] = 0.0f;
        min1[r] = 0.0f;
    }
    {
        const size_t nsb = cols / NX_QK_K;
        const unsigned char *p = src;
        size_t sb;
        for (sb = 0; sb < nsb; sb++, p += 144) {
            const nx_block_q8_k_act *NX_RESTRICT xb0 = x0 + sb;
            const nx_block_q8_k_act *NX_RESTRICT xb1 = x1 + sb;
            const float dx0 = xb0->d;
            const float dx1 = xb1->d;
            const __m128i bs0 = _mm_loadu_si128((const __m128i *)xb0->bsums);
            const __m128i bs1 = _mm_loadu_si128((const __m128i *)xb1->bsums);
            const int8_t *NX_RESTRICT qx0 = xb0->qs;
            const int8_t *NX_RESTRICT qx1 = xb1->qs;
            for (r = 0; r < 4; r++) {
                const unsigned char *NX_RESTRICT q = p + r * row_bytes;
                float dw = nx_f16_to_f32_fast(nx_load_u16(q));
                float dmin = nx_f16_to_f32_fast(nx_load_u16(q + 2));
                uint32_t sc_lo, sc_hi;
                __m128i mins16 = nx_unpack_k4_sm(q + 4, &sc_lo, &sc_hi);
                min0[r] += (dmin * dx0) * (float)nx_hsum_i32_128(_mm_madd_epi16(mins16, bs0));
                min1[r] += (dmin * dx1) * (float)nx_hsum_i32_128(_mm_madd_epi16(mins16, bs1));
                {
                    const unsigned char *NX_RESTRICT qs = q + 16;
                    __m256i s0 = _mm256_setzero_si256();
                    __m256i s1 = _mm256_setzero_si256();
                    int k;
                    for (k = 0; k < 4; k++) {
                        uint32_t sw = (k < 2) ? (sc_lo >> (16 * k)) : (sc_hi >> (16 * (k - 2)));
                        __m256i vsc0 = _mm256_set1_epi16((int16_t)(sw & 0xFF));
                        __m256i vsc1 = _mm256_set1_epi16((int16_t)((sw >> 8) & 0xFF));
                        __m256i qb = _mm256_loadu_si256((const __m256i *)(qs + 32 * k));
                        __m256i lo = _mm256_and_si256(qb, m4);
                        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);
                        s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)(qx0 + 64 * k))), vsc0));
                        s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(qx0 + 64 * k + 32))), vsc1));
                        s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)(qx1 + 64 * k))), vsc0));
                        s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(qx1 + 64 * k + 32))), vsc1));
                    }
                    acc0[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(dw * dx0), acc0[r]);
                    acc1[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_set1_ps(dw * dx1), acc1[r]);
                }
            }
        }
    }
    for (r = 0; r < 4; r++) {
        float b = bias ? bias[r] : 0.0f;
        float v0 = (nx_hsum_ps(acc0[r]) - min0[r]) + b;
        float v1 = (nx_hsum_ps(acc1[r]) - min1[r]) + b;
        y0[r] = accumulate ? (y0[r] + v0) : v0;
        y1[r] = accumulate ? (y1[r] + v1) : v1;
    }
}

NX_TARGET_AVX2 static void nx_q4_k_gemm_q8_r1_t2_seq(
    const unsigned char *NX_RESTRICT base, size_t row_bytes,
    const nx_block_q8_k_act *NX_RESTRICT x0, const nx_block_q8_k_act *NX_RESTRICT x1,
    size_t n_rows, size_t cols, float *NX_RESTRICT y0, float *NX_RESTRICT y1,
    const float *NX_RESTRICT bias, bool accumulate)
{
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const size_t nsb = cols / NX_QK_K;
    size_t r;
    for (r = 0; r < n_rows; r++) {
        const unsigned char *p = base + r * row_bytes;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        float min0 = 0.0f;
        float min1 = 0.0f;
        size_t sb;
        for (sb = 0; sb < nsb; sb++, p += 144) {
            _mm_prefetch((const char *)(p + 288), _MM_HINT_T0);
            _mm_prefetch((const char *)(p + 352), _MM_HINT_T0);
            {
                const nx_block_q8_k_act *NX_RESTRICT xb0 = x0 + sb;
                const nx_block_q8_k_act *NX_RESTRICT xb1 = x1 + sb;
                const float dx0 = xb0->d;
                const float dx1 = xb1->d;
                const __m128i bs0 = _mm_loadu_si128((const __m128i *)xb0->bsums);
                const __m128i bs1 = _mm_loadu_si128((const __m128i *)xb1->bsums);
                const int8_t *NX_RESTRICT qx0 = xb0->qs;
                const int8_t *NX_RESTRICT qx1 = xb1->qs;
                float dw = nx_f16_to_f32_fast(nx_load_u16(p));
                float dmin = nx_f16_to_f32_fast(nx_load_u16(p + 2));
                uint32_t sc_lo, sc_hi;
                __m128i mins16 = nx_unpack_k4_sm(p + 4, &sc_lo, &sc_hi);
                min0 += (dmin * dx0) * (float)nx_hsum_i32_128(_mm_madd_epi16(mins16, bs0));
                min1 += (dmin * dx1) * (float)nx_hsum_i32_128(_mm_madd_epi16(mins16, bs1));
                {
                    const unsigned char *NX_RESTRICT qs = p + 16;
                    __m256i s0 = _mm256_setzero_si256();
                    __m256i s1 = _mm256_setzero_si256();
                    int k;
                    for (k = 0; k < 4; k++) {
                        uint32_t sw = (k < 2) ? (sc_lo >> (16 * k)) : (sc_hi >> (16 * (k - 2)));
                        __m256i vsc0 = _mm256_set1_epi16((int16_t)(sw & 0xFF));
                        __m256i vsc1 = _mm256_set1_epi16((int16_t)((sw >> 8) & 0xFF));
                        __m256i qb = _mm256_loadu_si256((const __m256i *)(qs + 32 * k));
                        __m256i lo = _mm256_and_si256(qb, m4);
                        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);
                        s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)(qx0 + 64 * k))), vsc0));
                        s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(qx0 + 64 * k + 32))), vsc1));
                        s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)(qx1 + 64 * k))), vsc0));
                        s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(qx1 + 64 * k + 32))), vsc1));
                    }
                    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(dw * dx0), acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_set1_ps(dw * dx1), acc1);
                }
            }
        }
        {
            float b = bias ? bias[r] : 0.0f;
            float v0 = (nx_hsum_ps(acc0) - min0) + b;
            float v1 = (nx_hsum_ps(acc1) - min1) + b;
            y0[r] = accumulate ? (y0[r] + v0) : v0;
            y1[r] = accumulate ? (y1[r] + v1) : v1;
        }
    }
}

#define NX_Q4_K_GEMM_Q8_R1(NT)                                                               \
    NX_TARGET_AVX2 static void nx_q4_k_gemm_q8_r1_##NT(                                      \
        const unsigned char *NX_RESTRICT src,                                                \
        const unsigned char *NX_RESTRICT xq_base, size_t x_stride_bytes,                     \
        size_t cols, float *NX_RESTRICT y, size_t y_stride,                                  \
        float bias_val, bool accumulate)                                                     \
    {                                                                                        \
        const __m256i m4 = _mm256_set1_epi8(0x0F);                                           \
        const nx_block_q8_k_act *xt_base[NT];                                                \
        __m256 acc[NT];                                                                      \
        float min_acc[NT];                                                                   \
        size_t t;                                                                            \
        for (t = 0; t < (NT); t++) {                                                         \
            xt_base[t] = (const nx_block_q8_k_act *)(xq_base + t * x_stride_bytes);          \
            acc[t] = _mm256_setzero_ps();                                                    \
            min_acc[t] = 0.0f;                                                               \
        }                                                                                    \
        {                                                                                    \
            const size_t nsb = cols / NX_QK_K;                                               \
            const unsigned char *p = src;                                                    \
            size_t sb;                                                                       \
            for (sb = 0; sb < nsb; sb++, p += 144) {                                         \
                _mm_prefetch((const char *)(p + 288), _MM_HINT_T0);                          \
                _mm_prefetch((const char *)(p + 352), _MM_HINT_T0);                          \
                {                                                                            \
                    float dw = nx_f16_to_f32_fast(nx_load_u16(p));                           \
                    float dmin = nx_f16_to_f32_fast(nx_load_u16(p + 2));                     \
                    uint32_t sc_lo, sc_hi;                                                   \
                    __m128i mins16 = nx_unpack_k4_sm(p + 4, &sc_lo, &sc_hi);                 \
                    const unsigned char *NX_RESTRICT qs = p + 16;                            \
                    __m256i sumi[NT];                                                        \
                    int k;                                                                   \
                    for (t = 0; t < (NT); t++) sumi[t] = _mm256_setzero_si256();             \
                    for (k = 0; k < 4; k++) {                                                \
                        uint32_t sw = (k < 2) ? (sc_lo >> (16 * k)) : (sc_hi >> (16 * (k - 2))); \
                        __m256i qb = _mm256_loadu_si256((const __m256i *)(qs + 32 * k));     \
                        __m256i lo = _mm256_and_si256(qb, m4);                               \
                        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);         \
                        __m256i vsc0 = _mm256_set1_epi16((int16_t)(sw & 0xFF));              \
                        __m256i vsc1 = _mm256_set1_epi16((int16_t)((sw >> 8) & 0xFF));       \
                        for (t = 0; t < (NT); t++) {                                         \
                            const int8_t *NX_RESTRICT qx = xt_base[t][sb].qs + 64 * k;       \
                            __m256i p0 = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)qx)); \
                            __m256i p1 = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(qx + 32))); \
                            sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(p0, vsc0)); \
                            sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(p1, vsc1)); \
                        }                                                                    \
                    }                                                                        \
                    for (t = 0; t < (NT); t++) {                                             \
                        const nx_block_q8_k_act *NX_RESTRICT xt = xt_base[t] + sb;           \
                        float dx = xt->d;                                                    \
                        __m128i bs = _mm_loadu_si128((const __m128i *)xt->bsums);            \
                        min_acc[t] += (dmin * dx) * (float)nx_hsum_i32_128(_mm_madd_epi16(mins16, bs)); \
                        acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi[t]),                \
                                                 _mm256_set1_ps(dw * dx), acc[t]);           \
                    }                                                                        \
                }                                                                            \
            }                                                                                \
        }                                                                                    \
        for (t = 0; t < (NT); t++) {                                                         \
            float *NX_RESTRICT yp = y + t * y_stride;                                        \
            float v = (nx_hsum_ps(acc[t]) - min_acc[t]) + bias_val;                          \
            *yp = accumulate ? (*yp + v) : v;                                                \
        }                                                                                    \
    }

#define NX_Q4_K_GEMM_Q8_R1_WIDE(NT)                                                          \
    NX_TARGET_AVX2 static void nx_q4_k_gemm_q8_r1_##NT(                                      \
        const unsigned char *NX_RESTRICT src,                                                \
        const unsigned char *NX_RESTRICT xq_base, size_t x_stride_bytes,                     \
        size_t cols, float *NX_RESTRICT y, size_t y_stride,                                  \
        float bias_val, bool accumulate)                                                     \
    {                                                                                        \
        const __m256i m4 = _mm256_set1_epi8(0x0F);                                           \
        const nx_block_q8_k_act *xt_base[NT];                                                \
        __m256 acc[NT];                                                                      \
        float min_acc[NT];                                                                   \
        size_t t;                                                                            \
        for (t = 0; t < (NT); t++) {                                                         \
            xt_base[t] = (const nx_block_q8_k_act *)(xq_base + t * x_stride_bytes);          \
            acc[t] = _mm256_setzero_ps();                                                    \
            min_acc[t] = 0.0f;                                                               \
        }                                                                                    \
        {                                                                                    \
            const size_t nsb = cols / NX_QK_K;                                               \
            const unsigned char *p = src;                                                    \
            size_t sb;                                                                       \
            for (sb = 0; sb < nsb; sb++, p += 144) {                                         \
                float dw = nx_f16_to_f32_fast(nx_load_u16(p));                               \
                float dmin = nx_f16_to_f32_fast(nx_load_u16(p + 2));                         \
                uint32_t sc_lo, sc_hi;                                                       \
                __m128i mins16 = nx_unpack_k4_sm(p + 4, &sc_lo, &sc_hi);                     \
                const unsigned char *NX_RESTRICT qs = p + 16;                                \
                __m256i sumi[NT];                                                            \
                int k;                                                                       \
                for (t = 0; t < (NT); t++) sumi[t] = _mm256_setzero_si256();                 \
                for (k = 0; k < 4; k++) {                                                    \
                    uint32_t sw = (k < 2) ? (sc_lo >> (16 * k)) : (sc_hi >> (16 * (k - 2))); \
                    __m256i qb = _mm256_loadu_si256((const __m256i *)(qs + 32 * k));         \
                    __m256i nib = _mm256_and_si256(qb, m4);                                  \
                    __m256i vsc = _mm256_set1_epi16((int16_t)(sw & 0xFF));                   \
                    for (t = 0; t < (NT); t++) {                                             \
                        const int8_t *NX_RESTRICT qx = xt_base[t][sb].qs + 64 * k;           \
                        __m256i p16 = _mm256_maddubs_epi16(nib, _mm256_loadu_si256((const __m256i *)qx)); \
                        sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(p16, vsc));    \
                    }                                                                        \
                    nib = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);                    \
                    vsc = _mm256_set1_epi16((int16_t)((sw >> 8) & 0xFF));                    \
                    for (t = 0; t < (NT); t++) {                                             \
                        const int8_t *NX_RESTRICT qx = xt_base[t][sb].qs + 64 * k + 32;      \
                        __m256i p16 = _mm256_maddubs_epi16(nib, _mm256_loadu_si256((const __m256i *)qx)); \
                        sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(p16, vsc));    \
                    }                                                                        \
                }                                                                            \
                for (t = 0; t < (NT); t++) {                                                 \
                    const nx_block_q8_k_act *NX_RESTRICT xt = xt_base[t] + sb;               \
                    float dx = xt->d;                                                        \
                    __m128i bs = _mm_loadu_si128((const __m128i *)xt->bsums);                \
                    min_acc[t] += (dmin * dx) * (float)nx_hsum_i32_128(_mm_madd_epi16(mins16, bs)); \
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi[t]),                    \
                                             _mm256_set1_ps(dw * dx), acc[t]);               \
                }                                                                            \
            }                                                                                \
        }                                                                                    \
        for (t = 0; t < (NT); t++) {                                                         \
            float *NX_RESTRICT yp = y + t * y_stride;                                        \
            float v = (nx_hsum_ps(acc[t]) - min_acc[t]) + bias_val;                          \
            *yp = accumulate ? (*yp + v) : v;                                                \
        }                                                                                    \
    }

NX_Q4_K_GEMM_Q8_R1(1)
NX_Q4_K_GEMM_Q8_R1(2)
NX_Q4_K_GEMM_Q8_R1(3)
NX_Q4_K_GEMM_Q8_R1(4)
NX_Q4_K_GEMM_Q8_R1(5)
NX_Q4_K_GEMM_Q8_R1(6)
NX_Q4_K_GEMM_Q8_R1_WIDE(7)
NX_Q4_K_GEMM_Q8_R1_WIDE(8)
NX_Q4_K_GEMM_Q8_R1_WIDE(9)
NX_Q4_K_GEMM_Q8_R1_WIDE(10)

#define NX_Q5_K_GEMM_Q8_R1(NT)                                                               \
    NX_TARGET_AVX2 static void nx_q5_k_gemm_q8_r1_##NT(                                      \
        const unsigned char *NX_RESTRICT src,                                                \
        const unsigned char *NX_RESTRICT xq_base, size_t x_stride_bytes,                     \
        size_t cols, float *NX_RESTRICT y, size_t y_stride,                                  \
        float bias_val, bool accumulate)                                                     \
    {                                                                                        \
        const __m256i m4 = _mm256_set1_epi8(0x0F);                                           \
        const __m256i ones_b = _mm256_set1_epi16(0x0101);                                    \
        const nx_block_q8_k_act *xt_base[NT];                                                \
        __m256 acc[NT];                                                                      \
        float min_acc[NT];                                                                   \
        size_t t;                                                                            \
        for (t = 0; t < (NT); t++) {                                                         \
            xt_base[t] = (const nx_block_q8_k_act *)(xq_base + t * x_stride_bytes);          \
            acc[t] = _mm256_setzero_ps();                                                    \
            min_acc[t] = 0.0f;                                                               \
        }                                                                                    \
        {                                                                                    \
            const size_t nsb = cols / NX_QK_K;                                               \
            const unsigned char *p = src;                                                    \
            size_t sb;                                                                       \
            for (sb = 0; sb < nsb; sb++, p += 176) {                                         \
                _mm_prefetch((const char *)(p + 352), _MM_HINT_T0);                          \
                _mm_prefetch((const char *)(p + 416), _MM_HINT_T0);                          \
                {                                                                            \
                    float dw = nx_f16_to_f32_fast(nx_load_u16(p));                           \
                    float dmin = nx_f16_to_f32_fast(nx_load_u16(p + 2));                     \
                    uint32_t sc_lo, sc_hi;                                                   \
                    __m128i mins16 = nx_unpack_k4_sm(p + 4, &sc_lo, &sc_hi);                 \
                    __m256i qhb = _mm256_loadu_si256((const __m256i *)(p + 16));             \
                    const unsigned char *NX_RESTRICT qs = p + 48;                            \
                    __m256i sumi[NT];                                                        \
                    int k;                                                                   \
                    for (t = 0; t < (NT); t++) sumi[t] = _mm256_setzero_si256();             \
                    for (k = 0; k < 4; k++) {                                                \
                        uint32_t sw = (k < 2) ? (sc_lo >> (16 * k)) : (sc_hi >> (16 * (k - 2))); \
                        __m256i qb = _mm256_loadu_si256((const __m256i *)(qs + 32 * k));     \
                        __m256i b0, b1;                                                      \
                        switch (k) {                                                         \
                        case 0:                                                              \
                            b0 = _mm256_and_si256(qhb, ones_b);                              \
                            b1 = _mm256_and_si256(_mm256_srli_epi16(qhb, 1), ones_b);        \
                            break;                                                           \
                        case 1:                                                              \
                            b0 = _mm256_and_si256(_mm256_srli_epi16(qhb, 2), ones_b);        \
                            b1 = _mm256_and_si256(_mm256_srli_epi16(qhb, 3), ones_b);        \
                            break;                                                           \
                        case 2:                                                              \
                            b0 = _mm256_and_si256(_mm256_srli_epi16(qhb, 4), ones_b);        \
                            b1 = _mm256_and_si256(_mm256_srli_epi16(qhb, 5), ones_b);        \
                            break;                                                           \
                        default:                                                             \
                            b0 = _mm256_and_si256(_mm256_srli_epi16(qhb, 6), ones_b);        \
                            b1 = _mm256_and_si256(_mm256_srli_epi16(qhb, 7), ones_b);        \
                            break;                                                           \
                        }                                                                    \
                        {                                                                    \
                            __m256i lo = _mm256_or_si256(_mm256_and_si256(qb, m4),           \
                                                         _mm256_slli_epi16(b0, 4));          \
                            __m256i hi = _mm256_or_si256(                                    \
                                _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4),              \
                                _mm256_slli_epi16(b1, 4));                                   \
                            __m256i vsc0 = _mm256_set1_epi16((int16_t)(sw & 0xFF));          \
                            __m256i vsc1 = _mm256_set1_epi16((int16_t)((sw >> 8) & 0xFF));   \
                            for (t = 0; t < (NT); t++) {                                     \
                                const int8_t *NX_RESTRICT qx = xt_base[t][sb].qs + 64 * k;   \
                                __m256i p0 = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)qx)); \
                                __m256i p1 = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(qx + 32))); \
                                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(p0, vsc0)); \
                                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(p1, vsc1)); \
                            }                                                                \
                        }                                                                    \
                    }                                                                        \
                    for (t = 0; t < (NT); t++) {                                             \
                        const nx_block_q8_k_act *NX_RESTRICT xt = xt_base[t] + sb;           \
                        float dx = xt->d;                                                    \
                        __m128i bs = _mm_loadu_si128((const __m128i *)xt->bsums);            \
                        min_acc[t] += (dmin * dx) * (float)nx_hsum_i32_128(_mm_madd_epi16(mins16, bs)); \
                        acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi[t]),                \
                                                 _mm256_set1_ps(dw * dx), acc[t]);           \
                    }                                                                        \
                }                                                                            \
            }                                                                                \
        }                                                                                    \
        for (t = 0; t < (NT); t++) {                                                         \
            float *NX_RESTRICT yp = y + t * y_stride;                                        \
            float v = (nx_hsum_ps(acc[t]) - min_acc[t]) + bias_val;                          \
            *yp = accumulate ? (*yp + v) : v;                                                \
        }                                                                                    \
    }

#define NX_Q5_K_GEMM_Q8_R1_WIDE(NT)                                                          \
    NX_TARGET_AVX2 static void nx_q5_k_gemm_q8_r1_##NT(                                      \
        const unsigned char *NX_RESTRICT src,                                                \
        const unsigned char *NX_RESTRICT xq_base, size_t x_stride_bytes,                     \
        size_t cols, float *NX_RESTRICT y, size_t y_stride,                                  \
        float bias_val, bool accumulate)                                                     \
    {                                                                                        \
        const __m256i m4 = _mm256_set1_epi8(0x0F);                                           \
        const __m256i ones_b = _mm256_set1_epi16(0x0101);                                    \
        const nx_block_q8_k_act *xt_base[NT];                                                \
        __m256 acc[NT];                                                                      \
        float min_acc[NT];                                                                   \
        size_t t;                                                                            \
        for (t = 0; t < (NT); t++) {                                                         \
            xt_base[t] = (const nx_block_q8_k_act *)(xq_base + t * x_stride_bytes);          \
            acc[t] = _mm256_setzero_ps();                                                    \
            min_acc[t] = 0.0f;                                                               \
        }                                                                                    \
        {                                                                                    \
            const size_t nsb = cols / NX_QK_K;                                               \
            const unsigned char *p = src;                                                    \
            size_t sb;                                                                       \
            for (sb = 0; sb < nsb; sb++, p += 176) {                                         \
                float dw = nx_f16_to_f32_fast(nx_load_u16(p));                               \
                float dmin = nx_f16_to_f32_fast(nx_load_u16(p + 2));                         \
                uint32_t sc_lo, sc_hi;                                                       \
                __m128i mins16 = nx_unpack_k4_sm(p + 4, &sc_lo, &sc_hi);                     \
                __m256i qhb = _mm256_loadu_si256((const __m256i *)(p + 16));                 \
                const unsigned char *NX_RESTRICT qs = p + 48;                                \
                __m256i sumi[NT];                                                            \
                int k;                                                                       \
                for (t = 0; t < (NT); t++) sumi[t] = _mm256_setzero_si256();                 \
                for (k = 0; k < 4; k++) {                                                    \
                    uint32_t sw = (k < 2) ? (sc_lo >> (16 * k)) : (sc_hi >> (16 * (k - 2))); \
                    __m256i qb = _mm256_loadu_si256((const __m256i *)(qs + 32 * k));         \
                    __m256i b0, b1;                                                          \
                    switch (k) {                                                             \
                    case 0:                                                                  \
                        b0 = _mm256_and_si256(qhb, ones_b);                                  \
                        b1 = _mm256_and_si256(_mm256_srli_epi16(qhb, 1), ones_b);            \
                        break;                                                               \
                    case 1:                                                                  \
                        b0 = _mm256_and_si256(_mm256_srli_epi16(qhb, 2), ones_b);            \
                        b1 = _mm256_and_si256(_mm256_srli_epi16(qhb, 3), ones_b);            \
                        break;                                                               \
                    case 2:                                                                  \
                        b0 = _mm256_and_si256(_mm256_srli_epi16(qhb, 4), ones_b);            \
                        b1 = _mm256_and_si256(_mm256_srli_epi16(qhb, 5), ones_b);            \
                        break;                                                               \
                    default:                                                                 \
                        b0 = _mm256_and_si256(_mm256_srli_epi16(qhb, 6), ones_b);            \
                        b1 = _mm256_and_si256(_mm256_srli_epi16(qhb, 7), ones_b);            \
                        break;                                                               \
                    }                                                                        \
                    {                                                                        \
                        __m256i nib = _mm256_or_si256(_mm256_and_si256(qb, m4),              \
                                                      _mm256_slli_epi16(b0, 4));             \
                        __m256i vsc = _mm256_set1_epi16((int16_t)(sw & 0xFF));               \
                        for (t = 0; t < (NT); t++) {                                         \
                            const int8_t *NX_RESTRICT qx = xt_base[t][sb].qs + 64 * k;       \
                            __m256i p16 = _mm256_maddubs_epi16(nib, _mm256_loadu_si256((const __m256i *)qx)); \
                            sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(p16, vsc)); \
                        }                                                                    \
                        nib = _mm256_or_si256(                                               \
                            _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4),                  \
                            _mm256_slli_epi16(b1, 4));                                       \
                        vsc = _mm256_set1_epi16((int16_t)((sw >> 8) & 0xFF));                \
                        for (t = 0; t < (NT); t++) {                                         \
                            const int8_t *NX_RESTRICT qx = xt_base[t][sb].qs + 64 * k + 32;  \
                            __m256i p16 = _mm256_maddubs_epi16(nib, _mm256_loadu_si256((const __m256i *)qx)); \
                            sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(p16, vsc)); \
                        }                                                                    \
                    }                                                                        \
                }                                                                            \
                for (t = 0; t < (NT); t++) {                                                 \
                    const nx_block_q8_k_act *NX_RESTRICT xt = xt_base[t] + sb;               \
                    float dx = xt->d;                                                        \
                    __m128i bs = _mm_loadu_si128((const __m128i *)xt->bsums);                \
                    min_acc[t] += (dmin * dx) * (float)nx_hsum_i32_128(_mm_madd_epi16(mins16, bs)); \
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi[t]),                    \
                                             _mm256_set1_ps(dw * dx), acc[t]);               \
                }                                                                            \
            }                                                                                \
        }                                                                                    \
        for (t = 0; t < (NT); t++) {                                                         \
            float *NX_RESTRICT yp = y + t * y_stride;                                        \
            float v = (nx_hsum_ps(acc[t]) - min_acc[t]) + bias_val;                          \
            *yp = accumulate ? (*yp + v) : v;                                                \
        }                                                                                    \
    }

NX_Q5_K_GEMM_Q8_R1(1)
NX_Q5_K_GEMM_Q8_R1(2)
NX_Q5_K_GEMM_Q8_R1(3)
NX_Q5_K_GEMM_Q8_R1(4)
NX_Q5_K_GEMM_Q8_R1(5)
NX_Q5_K_GEMM_Q8_R1(6)
NX_Q5_K_GEMM_Q8_R1_WIDE(7)
NX_Q5_K_GEMM_Q8_R1_WIDE(8)

NX_TARGET_AVX2 static void nx_q4_0_gemm_q8_r4_t2(
    const unsigned char *NX_RESTRICT src, size_t row_bytes,
    const nx_block_q8_0_act *NX_RESTRICT x0, const nx_block_q8_0_act *NX_RESTRICT x1,
    size_t cols, float *NX_RESTRICT y0, float *NX_RESTRICT y1,
    const float *NX_RESTRICT bias, bool accumulate)
{
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0[4], acc1[4];
    float min0[4], min1[4];
    size_t r;
    for (r = 0; r < 4; r++) {
        acc0[r] = _mm256_setzero_ps();
        acc1[r] = _mm256_setzero_ps();
        min0[r] = 0.0f;
        min1[r] = 0.0f;
    }
    {
        const size_t nb = cols / NX_QK4_0;
        const unsigned char *p = src;
        size_t bi;
        for (bi = 0; bi < nb; bi++, p += 18) {
            const nx_block_q8_0_act *NX_RESTRICT xb0 = x0 + bi;
            const nx_block_q8_0_act *NX_RESTRICT xb1 = x1 + bi;
            const __m256i xv0 = _mm256_loadu_si256((const __m256i *)xb0->qs);
            const __m256i xv1 = _mm256_loadu_si256((const __m256i *)xb1->qs);
            const float dx0 = xb0->d;
            const float dx1 = xb1->d;
            const float ds0 = xb0->d_sum8;
            const float ds1 = xb1->d_sum8;
            for (r = 0; r < 4; r++) {
                const unsigned char *NX_RESTRICT q = p + r * row_bytes;
                float dw = nx_f16_to_f32_fast(nx_load_u16(q));
                __m128i qs = _mm_loadu_si128((const __m128i *)(q + 2));
                __m256i q32 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(qs, 4), qs), m4);
                __m256i i0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q32, xv0), ones16);
                __m256i i1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q32, xv1), ones16);
                acc0[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i0), _mm256_set1_ps(dw * dx0), acc0[r]);
                acc1[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i1), _mm256_set1_ps(dw * dx1), acc1[r]);
                min0[r] += dw * ds0;
                min1[r] += dw * ds1;
            }
        }
    }
    for (r = 0; r < 4; r++) {
        float b = bias ? bias[r] : 0.0f;
        float v0 = (nx_hsum_ps(acc0[r]) - min0[r]) + b;
        float v1 = (nx_hsum_ps(acc1[r]) - min1[r]) + b;
        y0[r] = accumulate ? (y0[r] + v0) : v0;
        y1[r] = accumulate ? (y1[r] + v1) : v1;
    }
}

NX_TARGET_AVX2 static void nx_q4_0_gemm_q8_r1_t2_seq(
    const unsigned char *NX_RESTRICT base, size_t row_bytes,
    const nx_block_q8_0_act *NX_RESTRICT x0, const nx_block_q8_0_act *NX_RESTRICT x1,
    size_t n_rows, size_t cols, float *NX_RESTRICT y0, float *NX_RESTRICT y1,
    const float *NX_RESTRICT bias, bool accumulate)
{
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const size_t nb = cols / NX_QK4_0;
    size_t r;
    for (r = 0; r < n_rows; r++) {
        const unsigned char *p = base + r * row_bytes;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        float min0 = 0.0f;
        float min1 = 0.0f;
        size_t bi;
        for (bi = 0; bi < nb; bi++, p += 18) {
            _mm_prefetch((const char *)(p + 360), _MM_HINT_T0);
            {
                const nx_block_q8_0_act *NX_RESTRICT xb0 = x0 + bi;
                const nx_block_q8_0_act *NX_RESTRICT xb1 = x1 + bi;
                float dw = nx_f16_to_f32_fast(nx_load_u16(p));
                __m128i qs = _mm_loadu_si128((const __m128i *)(p + 2));
                __m256i q32 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(qs, 4), qs), m4);
                __m256i i0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q32, _mm256_loadu_si256((const __m256i *)xb0->qs)), ones16);
                __m256i i1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q32, _mm256_loadu_si256((const __m256i *)xb1->qs)), ones16);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i0), _mm256_set1_ps(dw * xb0->d), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i1), _mm256_set1_ps(dw * xb1->d), acc1);
                min0 += dw * xb0->d_sum8;
                min1 += dw * xb1->d_sum8;
            }
        }
        {
            float b = bias ? bias[r] : 0.0f;
            float v0 = (nx_hsum_ps(acc0) - min0) + b;
            float v1 = (nx_hsum_ps(acc1) - min1) + b;
            y0[r] = accumulate ? (y0[r] + v0) : v0;
            y1[r] = accumulate ? (y1[r] + v1) : v1;
        }
    }
}

#define NX_Q4_0_GEMM_Q8_R1(NT)                                                               \
    NX_TARGET_AVX2 static void nx_q4_0_gemm_q8_r1_##NT(                                      \
        const unsigned char *NX_RESTRICT src,                                                \
        const unsigned char *NX_RESTRICT xq_base, size_t x_stride_bytes,                     \
        size_t cols, float *NX_RESTRICT y, size_t y_stride,                                  \
        float bias_val, bool accumulate)                                                     \
    {                                                                                        \
        const __m256i m4 = _mm256_set1_epi8(0x0F);                                           \
        const __m256i ones16 = _mm256_set1_epi16(1);                                         \
        const nx_block_q8_0_act *xt_base[NT];                                                \
        __m256 acc[NT];                                                                      \
        float min_acc[NT];                                                                   \
        size_t t;                                                                            \
        for (t = 0; t < (NT); t++) {                                                         \
            xt_base[t] = (const nx_block_q8_0_act *)(xq_base + t * x_stride_bytes);          \
            acc[t] = _mm256_setzero_ps();                                                    \
            min_acc[t] = 0.0f;                                                               \
        }                                                                                    \
        {                                                                                    \
            const size_t nb = cols / NX_QK4_0;                                               \
            const unsigned char *p = src;                                                    \
            size_t bi;                                                                       \
            for (bi = 0; bi < nb; bi++, p += 18) {                                           \
                _mm_prefetch((const char *)(p + 360), _MM_HINT_T0);                          \
                {                                                                            \
                    float dw = nx_f16_to_f32_fast(nx_load_u16(p));                           \
                    __m128i qs = _mm_loadu_si128((const __m128i *)(p + 2));                  \
                    __m256i q32 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(qs, 4), qs), m4); \
                    for (t = 0; t < (NT); t++) {                                             \
                        const nx_block_q8_0_act *NX_RESTRICT xt = xt_base[t] + bi;           \
                        __m256i i32 = _mm256_madd_epi16(                                     \
                            _mm256_maddubs_epi16(q32, _mm256_loadu_si256((const __m256i *)xt->qs)), \
                            ones16);                                                         \
                        acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i32),                    \
                                                 _mm256_set1_ps(dw * xt->d), acc[t]);        \
                        min_acc[t] += dw * xt->d_sum8;                                       \
                    }                                                                        \
                }                                                                            \
            }                                                                                \
        }                                                                                    \
        for (t = 0; t < (NT); t++) {                                                         \
            float *NX_RESTRICT yp = y + t * y_stride;                                        \
            float v = (nx_hsum_ps(acc[t]) - min_acc[t]) + bias_val;                          \
            *yp = accumulate ? (*yp + v) : v;                                                \
        }                                                                                    \
    }

NX_Q4_0_GEMM_Q8_R1(1)
NX_Q4_0_GEMM_Q8_R1(2)
NX_Q4_0_GEMM_Q8_R1(3)
NX_Q4_0_GEMM_Q8_R1(4)
NX_Q4_0_GEMM_Q8_R1(5)
NX_Q4_0_GEMM_Q8_R1(6)
NX_Q4_0_GEMM_Q8_R1(7)
NX_Q4_0_GEMM_Q8_R1(8)

#define NX_Q8_0_GEMM_Q8_R1(NT)                                                               \
    NX_TARGET_AVX2 static void nx_q8_0_gemm_q8_r1_##NT(                                      \
        const unsigned char *NX_RESTRICT src,                                                \
        const unsigned char *NX_RESTRICT xq_base, size_t x_stride_bytes,                     \
        size_t cols, float *NX_RESTRICT y, size_t y_stride,                                  \
        float bias_val, bool accumulate)                                                     \
    {                                                                                        \
        const __m256i ones16 = _mm256_set1_epi16(1);                                         \
        const nx_block_q8_0_act *xt_base[NT];                                                \
        __m256 acc[NT];                                                                      \
        size_t t;                                                                            \
        for (t = 0; t < (NT); t++) {                                                         \
            xt_base[t] = (const nx_block_q8_0_act *)(xq_base + t * x_stride_bytes);          \
            acc[t] = _mm256_setzero_ps();                                                    \
        }                                                                                    \
        {                                                                                    \
            const size_t nb = cols / NX_QK8_0;                                               \
            const unsigned char *p = src;                                                    \
            size_t bi;                                                                       \
            for (bi = 0; bi < nb; bi++, p += 34) {                                           \
                _mm_prefetch((const char *)(p + 340), _MM_HINT_T0);                          \
                {                                                                            \
                    float dw = nx_f16_to_f32_fast(nx_load_u16(p));                           \
                    __m256i w32 = _mm256_loadu_si256((const __m256i *)(p + 2));              \
                    __m256i aw = _mm256_sign_epi8(w32, w32);                                 \
                    for (t = 0; t < (NT); t++) {                                             \
                        const nx_block_q8_0_act *NX_RESTRICT xt = xt_base[t] + bi;           \
                        __m256i sx = _mm256_sign_epi8(                                       \
                            _mm256_loadu_si256((const __m256i *)xt->qs), w32);               \
                        __m256i i32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16); \
                        acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i32),                    \
                                                 _mm256_set1_ps(dw * xt->d), acc[t]);        \
                    }                                                                        \
                }                                                                            \
            }                                                                                \
        }                                                                                    \
        for (t = 0; t < (NT); t++) {                                                         \
            float *NX_RESTRICT yp = y + t * y_stride;                                        \
            float v = nx_hsum_ps(acc[t]) + bias_val;                                         \
            *yp = accumulate ? (*yp + v) : v;                                                \
        }                                                                                    \
    }

NX_Q8_0_GEMM_Q8_R1(1)
NX_Q8_0_GEMM_Q8_R1(2)
NX_Q8_0_GEMM_Q8_R1(3)
NX_Q8_0_GEMM_Q8_R1(4)
NX_Q8_0_GEMM_Q8_R1(5)
NX_Q8_0_GEMM_Q8_R1(6)
NX_Q8_0_GEMM_Q8_R1(7)
NX_Q8_0_GEMM_Q8_R1(8)

NX_TARGET_AVX2 void nx_avx2_quant_rows_q8(int type, const void *src, size_t row_bytes,
                                          const void *xq, size_t n_rows, size_t cols,
                                          float *NX_RESTRICT y, const float *NX_RESTRICT bias,
                                          bool accumulate)
{
    const unsigned char *base = (const unsigned char *)src;
    const int tile = nx_config()->row_tile;
    size_t r = 0;

    switch (type) {
    case NX_TYPE_Q4_K: {
        const nx_block_q8_k_act *xb = (const nx_block_q8_k_act *)xq;
        if (tile == 1) {
            nx_q4_k_rows_q8_seq(base, row_bytes, xb, n_rows, cols, y, bias, accumulate);
            break;
        }
        if (tile >= 8) {
            while (r + 8 <= n_rows) {
                nx_q4_k_rows_q8_8(base + r * row_bytes, row_bytes, xb, cols, y + r,
                                  bias ? bias + r : NULL, accumulate);
                r += 8;
            }
        }
        while (tile >= 4 && r + 4 <= n_rows) {
            nx_q4_k_rows_q8_4(base + r * row_bytes, row_bytes, xb, cols, y + r,
                              bias ? bias + r : NULL, accumulate);
            r += 4;
        }
        if (r < n_rows) {
            nx_q4_k_rows_q8_seq(base + r * row_bytes, row_bytes, xb, n_rows - r, cols, y + r,
                                bias ? bias + r : NULL, accumulate);
        }
        break;
    }
    case NX_TYPE_Q5_K: {
        const nx_block_q8_k_act *xb = (const nx_block_q8_k_act *)xq;
        if (tile == 1) {
            nx_q5_k_rows_q8_seq(base, row_bytes, xb, n_rows, cols, y, bias, accumulate);
            break;
        }
        if (tile >= 8) {
            while (r + 8 <= n_rows) {
                nx_q5_k_rows_q8_8(base + r * row_bytes, row_bytes, xb, cols, y + r,
                                  bias ? bias + r : NULL, accumulate);
                r += 8;
            }
        }
        while (tile >= 4 && r + 4 <= n_rows) {
            nx_q5_k_rows_q8_4(base + r * row_bytes, row_bytes, xb, cols, y + r,
                              bias ? bias + r : NULL, accumulate);
            r += 4;
        }
        if (r < n_rows) {
            nx_q5_k_rows_q8_seq(base + r * row_bytes, row_bytes, xb, n_rows - r, cols, y + r,
                                bias ? bias + r : NULL, accumulate);
        }
        break;
    }
    case NX_TYPE_Q4_0: {
        const nx_block_q8_0_act *xb = (const nx_block_q8_0_act *)xq;
        if (tile == 1) {
            nx_q4_0_rows_q8_seq(base, row_bytes, xb, n_rows, cols, y, bias, accumulate);
            break;
        }
        if (tile >= 8) {
            while (r + 8 <= n_rows) {
                nx_q4_0_rows_q8_8(base + r * row_bytes, row_bytes, xb, cols, y + r,
                                  bias ? bias + r : NULL, accumulate);
                r += 8;
            }
        }
        while (tile >= 4 && r + 4 <= n_rows) {
            nx_q4_0_rows_q8_4(base + r * row_bytes, row_bytes, xb, cols, y + r,
                              bias ? bias + r : NULL, accumulate);
            r += 4;
        }
        if (r < n_rows) {
            nx_q4_0_rows_q8_seq(base + r * row_bytes, row_bytes, xb, n_rows - r, cols, y + r,
                                bias ? bias + r : NULL, accumulate);
        }
        break;
    }
    case NX_TYPE_Q8_0: {
        const nx_block_q8_0_act *xb = (const nx_block_q8_0_act *)xq;
        if (tile == 1) {
            nx_q8_0_rows_q8_seq(base, row_bytes, xb, n_rows, cols, y, bias, accumulate);
            break;
        }
        if (tile >= 8) {
            while (r + 8 <= n_rows) {
                nx_q8_0_rows_q8_8(base + r * row_bytes, row_bytes, xb, cols, y + r,
                                  bias ? bias + r : NULL, accumulate);
                r += 8;
            }
        }
        while (tile >= 4 && r + 4 <= n_rows) {
            nx_q8_0_rows_q8_4(base + r * row_bytes, row_bytes, xb, cols, y + r,
                              bias ? bias + r : NULL, accumulate);
            r += 4;
        }
        if (r < n_rows) {
            nx_q8_0_rows_q8_seq(base + r * row_bytes, row_bytes, xb, n_rows - r, cols, y + r,
                                bias ? bias + r : NULL, accumulate);
        }
        break;
    }
    default:
        break;
    }
}

NX_TARGET_AVX2 void nx_avx2_quant_gemm_q8(int type, const void *src, size_t row_bytes,
                                          const void *xq, size_t x_stride_bytes,
                                          size_t n_tokens, size_t n_rows, size_t cols,
                                          float *NX_RESTRICT y, size_t y_stride,
                                          const float *NX_RESTRICT bias, bool accumulate)
{
    if (n_tokens == 0 || n_rows == 0) {
        return;
    }
    if (n_tokens == 1) {
        nx_avx2_quant_rows_q8(type, src, row_bytes, xq, n_rows, cols, y, bias, accumulate);
        return;
    }
    {
        const unsigned char *base = (const unsigned char *)src;
        const unsigned char *xb = (const unsigned char *)xq;

        if (n_tokens == 2 && (type == NX_TYPE_Q4_K || type == NX_TYPE_Q4_0)) {
            const int ptile = nx_config()->pair_row_tile;
            size_t r = 0;
            if (type == NX_TYPE_Q4_K) {
                const nx_block_q8_k_act *x0 = (const nx_block_q8_k_act *)xb;
                const nx_block_q8_k_act *x1 = (const nx_block_q8_k_act *)(xb + x_stride_bytes);
                if (ptile < 4) {
                    nx_q4_k_gemm_q8_r1_t2_seq(base, row_bytes, x0, x1, n_rows, cols,
                                              y, y + y_stride, bias, accumulate);
                    return;
                }
                while (r + 4 <= n_rows) {
                    nx_q4_k_gemm_q8_r4_t2(base + r * row_bytes, row_bytes, x0, x1, cols,
                                          y + r, y + y_stride + r, bias ? bias + r : NULL,
                                          accumulate);
                    r += 4;
                }
                if (r < n_rows) {
                    nx_q4_k_gemm_q8_r1_t2_seq(base + r * row_bytes, row_bytes, x0, x1,
                                              n_rows - r, cols, y + r, y + y_stride + r,
                                              bias ? bias + r : NULL, accumulate);
                }
            } else {
                const nx_block_q8_0_act *x0 = (const nx_block_q8_0_act *)xb;
                const nx_block_q8_0_act *x1 = (const nx_block_q8_0_act *)(xb + x_stride_bytes);
                if (ptile < 4) {
                    nx_q4_0_gemm_q8_r1_t2_seq(base, row_bytes, x0, x1, n_rows, cols,
                                              y, y + y_stride, bias, accumulate);
                    return;
                }
                while (r + 4 <= n_rows) {
                    nx_q4_0_gemm_q8_r4_t2(base + r * row_bytes, row_bytes, x0, x1, cols,
                                          y + r, y + y_stride + r, bias ? bias + r : NULL,
                                          accumulate);
                    r += 4;
                }
                if (r < n_rows) {
                    nx_q4_0_gemm_q8_r1_t2_seq(base + r * row_bytes, row_bytes, x0, x1,
                                              n_rows - r, cols, y + r, y + y_stride + r,
                                              bias ? bias + r : NULL, accumulate);
                }
            }
            return;
        }

        {
            const size_t max_tile = (type == NX_TYPE_Q4_K) ? 10 : 8;
            size_t t0 = 0;
            while (t0 < n_tokens) {
                size_t nt = n_tokens - t0;
                if (nt > max_tile) {
                    nt = max_tile;
                }
                {
                    const unsigned char *xt = xb + t0 * x_stride_bytes;
                    float *yt = y + t0 * y_stride;
                    size_t r;
                    for (r = 0; r < n_rows; r++) {
                        const unsigned char *row = base + r * row_bytes;
                        float bv = bias ? bias[r] : 0.0f;
                        float *yr = yt + r;
                        switch (type) {
                        case NX_TYPE_Q4_K:
                            switch (nt) {
                            case 10: nx_q4_k_gemm_q8_r1_10(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 9:  nx_q4_k_gemm_q8_r1_9(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 8:  nx_q4_k_gemm_q8_r1_8(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 7:  nx_q4_k_gemm_q8_r1_7(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 6:  nx_q4_k_gemm_q8_r1_6(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 5:  nx_q4_k_gemm_q8_r1_5(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 4:  nx_q4_k_gemm_q8_r1_4(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 3:  nx_q4_k_gemm_q8_r1_3(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 2:  nx_q4_k_gemm_q8_r1_2(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            default: nx_q4_k_gemm_q8_r1_1(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            }
                            break;
                        case NX_TYPE_Q5_K:
                            switch (nt) {
                            case 8:  nx_q5_k_gemm_q8_r1_8(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 7:  nx_q5_k_gemm_q8_r1_7(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 6:  nx_q5_k_gemm_q8_r1_6(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 5:  nx_q5_k_gemm_q8_r1_5(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 4:  nx_q5_k_gemm_q8_r1_4(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 3:  nx_q5_k_gemm_q8_r1_3(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 2:  nx_q5_k_gemm_q8_r1_2(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            default: nx_q5_k_gemm_q8_r1_1(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            }
                            break;
                        case NX_TYPE_Q4_0:
                            switch (nt) {
                            case 8:  nx_q4_0_gemm_q8_r1_8(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 7:  nx_q4_0_gemm_q8_r1_7(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 6:  nx_q4_0_gemm_q8_r1_6(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 5:  nx_q4_0_gemm_q8_r1_5(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 4:  nx_q4_0_gemm_q8_r1_4(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 3:  nx_q4_0_gemm_q8_r1_3(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 2:  nx_q4_0_gemm_q8_r1_2(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            default: nx_q4_0_gemm_q8_r1_1(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            }
                            break;
                        case NX_TYPE_Q8_0:
                            switch (nt) {
                            case 8:  nx_q8_0_gemm_q8_r1_8(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 7:  nx_q8_0_gemm_q8_r1_7(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 6:  nx_q8_0_gemm_q8_r1_6(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 5:  nx_q8_0_gemm_q8_r1_5(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 4:  nx_q8_0_gemm_q8_r1_4(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 3:  nx_q8_0_gemm_q8_r1_3(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            case 2:  nx_q8_0_gemm_q8_r1_2(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            default: nx_q8_0_gemm_q8_r1_1(row, xt, x_stride_bytes, cols, yr, y_stride, bv, accumulate); break;
                            }
                            break;
                        default:
                            break;
                        }
                    }
                }
                t0 += nt;
            }
        }
    }
}

NX_TARGET_AVX2 bool nx_avx2_dequantize_row(int type, const void *src, float *NX_RESTRICT dst,
                                           size_t n)
{
    switch (type) {
    case NX_TYPE_F32:
        memcpy(dst, src, n * sizeof(float));
        return true;
    case NX_TYPE_F16:
        nx_avx2_convert_f16((const uint16_t *)src, dst, n);
        return true;
    case NX_TYPE_BF16:
        nx_avx2_convert_bf16((const uint16_t *)src, dst, n);
        return true;
    case NX_TYPE_Q4_0: {
        if ((n & 31u) != 0) return false;
        const __m128i m4 = _mm_set1_epi8(0x0F);
        const __m256 neg8 = _mm256_set1_ps(-8.0f);
        const unsigned char *p = (const unsigned char *)src;
        size_t off;
        for (off = 0; off < n; off += 32, p += 18) {
            _mm_prefetch((const char *)(p + 288), _MM_HINT_T0);
            {
                __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p)));
                __m256 neg8d = _mm256_mul_ps(dv, neg8);
                __m128i qs = _mm_loadu_si128((const __m128i *)(p + 2));
                __m128i lo = _mm_and_si128(qs, m4);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(qs, 4), m4);
                float *NX_RESTRICT out = dst + off;
                _mm256_storeu_ps(out + 0,  _mm256_fmadd_ps(nx_cvt8u(lo), dv, neg8d));
                _mm256_storeu_ps(out + 8,  _mm256_fmadd_ps(nx_cvt8u(_mm_srli_si128(lo, 8)), dv, neg8d));
                _mm256_storeu_ps(out + 16, _mm256_fmadd_ps(nx_cvt8u(hi), dv, neg8d));
                _mm256_storeu_ps(out + 24, _mm256_fmadd_ps(nx_cvt8u(_mm_srli_si128(hi, 8)), dv, neg8d));
            }
        }
        return true;
    }
    case NX_TYPE_Q8_0: {
        if ((n & 31u) != 0) return false;
        const unsigned char *p = (const unsigned char *)src;
        size_t off;
        for (off = 0; off < n; off += 32, p += 34) {
            _mm_prefetch((const char *)(p + 272), _MM_HINT_T0);
            {
                __m256 dv = _mm256_cvtph_ps(_mm_set1_epi16((int16_t)nx_load_u16(p)));
                __m128i aa = _mm_loadu_si128((const __m128i *)(p + 2));
                __m128i bb = _mm_loadu_si128((const __m128i *)(p + 18));
                float *NX_RESTRICT out = dst + off;
                _mm256_storeu_ps(out + 0,  _mm256_mul_ps(nx_cvt8i(aa), dv));
                _mm256_storeu_ps(out + 8,  _mm256_mul_ps(nx_cvt8i(_mm_srli_si128(aa, 8)), dv));
                _mm256_storeu_ps(out + 16, _mm256_mul_ps(nx_cvt8i(bb), dv));
                _mm256_storeu_ps(out + 24, _mm256_mul_ps(nx_cvt8i(_mm_srli_si128(bb, 8)), dv));
            }
        }
        return true;
    }
    case NX_TYPE_Q4_K: {
        if ((n & 255u) != 0) return false;
        const __m256i m4 = _mm256_set1_epi8(0x0F);
        const unsigned char *p = (const unsigned char *)src;
        size_t off;
        for (off = 0; off < n; off += 256, p += 144) {
            _mm_prefetch((const char *)(p + 288), _MM_HINT_T0);
            _mm_prefetch((const char *)(p + 352), _MM_HINT_T0);
            {
                float d = nx_f16_to_f32_fast(nx_load_u16(p));
                float dmin = nx_f16_to_f32_fast(nx_load_u16(p + 2));
                uint32_t u0, u1, u2;
                memcpy(&u0, p + 4, 4);
                memcpy(&u1, p + 8, 4);
                memcpy(&u2, p + 12, 4);
                {
                    uint32_t sc_lo = u0 & 0x3f3f3f3fu;
                    uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | ((u0 >> 2) & 0x30303030u);
                    uint32_t mn_lo = u1 & 0x3f3f3f3fu;
                    uint32_t mn_hi = ((u2 >> 4) & 0x0f0f0f0fu) | ((u1 >> 2) & 0x30303030u);
                    const unsigned char *NX_RESTRICT qs = p + 16;
                    int k;
                    for (k = 0; k < 4; k++) {
                        uint32_t sw = (k < 2) ? (sc_lo >> (16 * k)) : (sc_hi >> (16 * (k - 2)));
                        uint32_t mw = (k < 2) ? (mn_lo >> (16 * k)) : (mn_hi >> (16 * (k - 2)));
                        __m256 dl0 = _mm256_set1_ps(d * (float)(sw & 0xFF));
                        __m256 ml0 = _mm256_set1_ps(dmin * (float)(mw & 0xFF));
                        __m256 dl1 = _mm256_set1_ps(d * (float)((sw >> 8) & 0xFF));
                        __m256 ml1 = _mm256_set1_ps(dmin * (float)((mw >> 8) & 0xFF));
                        __m256i qb = _mm256_loadu_si256((const __m256i *)(qs + 32 * k));
                        __m256i lo = _mm256_and_si256(qb, m4);
                        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);
                        __m128i l0 = _mm256_castsi256_si128(lo);
                        __m128i l1 = _mm256_extracti128_si256(lo, 1);
                        __m128i h0 = _mm256_castsi256_si128(hi);
                        __m128i h1 = _mm256_extracti128_si256(hi, 1);
                        float *NX_RESTRICT out = dst + off + (size_t)k * 64;
                        _mm256_storeu_ps(out + 0,  _mm256_fmsub_ps(dl0, nx_cvt8u(l0), ml0));
                        _mm256_storeu_ps(out + 8,  _mm256_fmsub_ps(dl0, nx_cvt8u(_mm_srli_si128(l0, 8)), ml0));
                        _mm256_storeu_ps(out + 16, _mm256_fmsub_ps(dl0, nx_cvt8u(l1), ml0));
                        _mm256_storeu_ps(out + 24, _mm256_fmsub_ps(dl0, nx_cvt8u(_mm_srli_si128(l1, 8)), ml0));
                        _mm256_storeu_ps(out + 32, _mm256_fmsub_ps(dl1, nx_cvt8u(h0), ml1));
                        _mm256_storeu_ps(out + 40, _mm256_fmsub_ps(dl1, nx_cvt8u(_mm_srli_si128(h0, 8)), ml1));
                        _mm256_storeu_ps(out + 48, _mm256_fmsub_ps(dl1, nx_cvt8u(h1), ml1));
                        _mm256_storeu_ps(out + 56, _mm256_fmsub_ps(dl1, nx_cvt8u(_mm_srli_si128(h1, 8)), ml1));
                    }
                }
            }
        }
        return true;
    }
    case NX_TYPE_Q5_K: {
        if ((n & 255u) != 0) return false;
        const __m256i m4 = _mm256_set1_epi8(0x0F);
        const __m256i ones_b = _mm256_set1_epi16(0x0101);
        const unsigned char *p = (const unsigned char *)src;
        size_t off;
        for (off = 0; off < n; off += 256, p += 176) {
            _mm_prefetch((const char *)(p + 352), _MM_HINT_T0);
            _mm_prefetch((const char *)(p + 416), _MM_HINT_T0);
            {
                float d = nx_f16_to_f32_fast(nx_load_u16(p));
                float dmin = nx_f16_to_f32_fast(nx_load_u16(p + 2));
                uint32_t u0, u1, u2;
                memcpy(&u0, p + 4, 4);
                memcpy(&u1, p + 8, 4);
                memcpy(&u2, p + 12, 4);
                {
                    uint32_t sc_lo = u0 & 0x3f3f3f3fu;
                    uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | ((u0 >> 2) & 0x30303030u);
                    uint32_t mn_lo = u1 & 0x3f3f3f3fu;
                    uint32_t mn_hi = ((u2 >> 4) & 0x0f0f0f0fu) | ((u1 >> 2) & 0x30303030u);
                    __m256i qhb = _mm256_loadu_si256((const __m256i *)(p + 16));
                    const unsigned char *NX_RESTRICT qs = p + 48;
                    int k;
                    for (k = 0; k < 4; k++) {
                        uint32_t sw = (k < 2) ? (sc_lo >> (16 * k)) : (sc_hi >> (16 * (k - 2)));
                        uint32_t mw = (k < 2) ? (mn_lo >> (16 * k)) : (mn_hi >> (16 * (k - 2)));
                        __m256 dl0 = _mm256_set1_ps(d * (float)(sw & 0xFF));
                        __m256 ml0 = _mm256_set1_ps(dmin * (float)(mw & 0xFF));
                        __m256 dl1 = _mm256_set1_ps(d * (float)((sw >> 8) & 0xFF));
                        __m256 ml1 = _mm256_set1_ps(dmin * (float)((mw >> 8) & 0xFF));
                        __m256i qb = _mm256_loadu_si256((const __m256i *)(qs + 32 * k));
                        __m256i b0, b1;
                        switch (k) {
                        case 0:
                            b0 = _mm256_and_si256(qhb, ones_b);
                            b1 = _mm256_and_si256(_mm256_srli_epi16(qhb, 1), ones_b);
                            break;
                        case 1:
                            b0 = _mm256_and_si256(_mm256_srli_epi16(qhb, 2), ones_b);
                            b1 = _mm256_and_si256(_mm256_srli_epi16(qhb, 3), ones_b);
                            break;
                        case 2:
                            b0 = _mm256_and_si256(_mm256_srli_epi16(qhb, 4), ones_b);
                            b1 = _mm256_and_si256(_mm256_srli_epi16(qhb, 5), ones_b);
                            break;
                        default:
                            b0 = _mm256_and_si256(_mm256_srli_epi16(qhb, 6), ones_b);
                            b1 = _mm256_and_si256(_mm256_srli_epi16(qhb, 7), ones_b);
                            break;
                        }
                        {
                            __m256i lo = _mm256_or_si256(_mm256_and_si256(qb, m4), _mm256_slli_epi16(b0, 4));
                            __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qb, 4), m4),
                                                         _mm256_slli_epi16(b1, 4));
                            __m128i l0 = _mm256_castsi256_si128(lo);
                            __m128i l1 = _mm256_extracti128_si256(lo, 1);
                            __m128i h0 = _mm256_castsi256_si128(hi);
                            __m128i h1 = _mm256_extracti128_si256(hi, 1);
                            float *NX_RESTRICT out = dst + off + (size_t)k * 64;
                            _mm256_storeu_ps(out + 0,  _mm256_fmsub_ps(dl0, nx_cvt8u(l0), ml0));
                            _mm256_storeu_ps(out + 8,  _mm256_fmsub_ps(dl0, nx_cvt8u(_mm_srli_si128(l0, 8)), ml0));
                            _mm256_storeu_ps(out + 16, _mm256_fmsub_ps(dl0, nx_cvt8u(l1), ml0));
                            _mm256_storeu_ps(out + 24, _mm256_fmsub_ps(dl0, nx_cvt8u(_mm_srli_si128(l1, 8)), ml0));
                            _mm256_storeu_ps(out + 32, _mm256_fmsub_ps(dl1, nx_cvt8u(h0), ml1));
                            _mm256_storeu_ps(out + 40, _mm256_fmsub_ps(dl1, nx_cvt8u(_mm_srli_si128(h0, 8)), ml1));
                            _mm256_storeu_ps(out + 48, _mm256_fmsub_ps(dl1, nx_cvt8u(h1), ml1));
                            _mm256_storeu_ps(out + 56, _mm256_fmsub_ps(dl1, nx_cvt8u(_mm_srli_si128(h1, 8)), ml1));
                        }
                    }
                }
            }
        }
        return true;
    }
    default:
        return false;
    }
}

