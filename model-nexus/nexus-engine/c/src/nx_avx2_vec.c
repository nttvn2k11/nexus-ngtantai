#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "nx_core.h"
#include "nx_internal.h"

#if defined(__clang__) || defined(__GNUC__)
#define NX_TARGET_AVX2 __attribute__((target("avx2,fma,f16c")))
#elif defined(_MSC_VER)
#define NX_TARGET_AVX2
#else
#define NX_TARGET_AVX2
#endif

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

NX_TARGET_AVX2 static inline float nx_hmax_ps(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_max_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_max_ps(s, sh);
    __m128 sh2 = _mm_movehl_ps(sh, s);
    s = _mm_max_ss(s, sh2);
    return _mm_cvtss_f32(s);
}

NX_TARGET_AVX2 static inline __m256 nx_bf16_ps8(const uint16_t *p)
{
    return _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p)), 16));
}

NX_TARGET_AVX2 static inline __m256 nx_exp_ps(__m256 x)
{
    __m256 exp_hi = _mm256_set1_ps(88.3762626647949f);
    __m256 exp_lo = _mm256_set1_ps(-88.3762626647949f);
    __m256 log2e = _mm256_set1_ps(1.4426950408889634074f);
    __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    x = _mm256_min_ps(_mm256_max_ps(x, exp_lo), exp_hi);
    __m256 n = _mm256_floor_ps(_mm256_fmadd_ps(x, log2e, _mm256_set1_ps(0.5f)));
    __m256 r = _mm256_fnmadd_ps(n, ln2_hi, x);
    r = _mm256_fnmadd_ps(n, ln2_lo, r);
    __m256 z = _mm256_mul_ps(r, r);
    __m256 p = _mm256_set1_ps(1.98756915e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, z, r);
    p = _mm256_add_ps(p, _mm256_set1_ps(1.0f));
    __m256i e = _mm256_cvtps_epi32(n);
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(e, _mm256_set1_epi32(0x7f)), 23));
    return _mm256_mul_ps(p, pow2n);
}

NX_TARGET_AVX2 static inline __m256 nx_sigmoid_ps(__m256 x)
{
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 two = _mm256_set1_ps(2.0f);
    __m256 z = _mm256_add_ps(one, nx_exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), x)));
    __m256 r = _mm256_rcp_ps(z);
    r = _mm256_mul_ps(r, _mm256_fnmadd_ps(z, r, two));
    return r;
}

NX_TARGET_AVX2 float nx_avx2_dot_f32(const float *a, const float *b, size_t n)
{
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    size_t i = 0;
    while (i + 128 <= n) {
        _mm_prefetch((const char *)(a + i + 256), _MM_HINT_T0);
        _mm_prefetch((const char *)(b + i + 256), _MM_HINT_T0);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), a3);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 32), _mm256_loadu_ps(b + i + 32), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 40), _mm256_loadu_ps(b + i + 40), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 48), _mm256_loadu_ps(b + i + 48), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 56), _mm256_loadu_ps(b + i + 56), a3);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 64), _mm256_loadu_ps(b + i + 64), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 72), _mm256_loadu_ps(b + i + 72), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 80), _mm256_loadu_ps(b + i + 80), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 88), _mm256_loadu_ps(b + i + 88), a3);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 96), _mm256_loadu_ps(b + i + 96), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 104), _mm256_loadu_ps(b + i + 104), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 112), _mm256_loadu_ps(b + i + 112), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 120), _mm256_loadu_ps(b + i + 120), a3);
        i += 128;
    }
    while (i + 32 <= n) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), a3);
        i += 32;
    }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    while (i + 8 <= n) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
        i += 8;
    }
    float r = nx_hsum_ps(acc);
    while (i < n) {
        r += a[i] * b[i];
        i += 1;
    }
    return r;
}

NX_TARGET_AVX2 float nx_avx2_dot_f16(const uint16_t *src, const float *x, size_t n)
{
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    size_t i = 0;
    while (i + 128 <= n) {
        _mm_prefetch((const char *)(src + i + 256), _MM_HINT_T0);
        _mm_prefetch((const char *)(x + i + 256), _MM_HINT_T0);
        __m256 f0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i)));
        __m256 f1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 8)));
        __m256 f2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 16)));
        __m256 f3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 24)));
        a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + i + 8), a1);
        a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x + i + 16), a2);
        a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x + i + 24), a3);
        f0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 32)));
        f1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 40)));
        f2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 48)));
        f3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 56)));
        a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + i + 32), a0);
        a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + i + 40), a1);
        a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x + i + 48), a2);
        a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x + i + 56), a3);
        f0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 64)));
        f1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 72)));
        f2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 80)));
        f3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 88)));
        a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + i + 64), a0);
        a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + i + 72), a1);
        a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x + i + 80), a2);
        a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x + i + 88), a3);
        f0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 96)));
        f1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 104)));
        f2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 112)));
        f3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 120)));
        a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + i + 96), a0);
        a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + i + 104), a1);
        a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x + i + 112), a2);
        a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x + i + 120), a3);
        i += 128;
    }
    while (i + 32 <= n) {
        __m256 f0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i)));
        __m256 f1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 8)));
        __m256 f2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 16)));
        __m256 f3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 24)));
        a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + i + 8), a1);
        a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x + i + 16), a2);
        a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x + i + 24), a3);
        i += 32;
    }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    while (i + 8 <= n) {
        __m256 f = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i)));
        acc = _mm256_fmadd_ps(f, _mm256_loadu_ps(x + i), acc);
        i += 8;
    }
    float r = nx_hsum_ps(acc);
    while (i < n) {
        r += nx_fp16_to_fp32(src[i]) * x[i];
        i += 1;
    }
    return r;
}

NX_TARGET_AVX2 float nx_avx2_dot_f16_self(const uint16_t *src, size_t n)
{
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    size_t i = 0;
    while (i + 128 <= n) {
        _mm_prefetch((const char *)(src + i + 256), _MM_HINT_T0);
        __m256 f0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i)));
        __m256 f1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 8)));
        __m256 f2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 16)));
        __m256 f3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 24)));
        a0 = _mm256_fmadd_ps(f0, f0, a0);
        a1 = _mm256_fmadd_ps(f1, f1, a1);
        a2 = _mm256_fmadd_ps(f2, f2, a2);
        a3 = _mm256_fmadd_ps(f3, f3, a3);
        f0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 32)));
        f1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 40)));
        f2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 48)));
        f3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 56)));
        a0 = _mm256_fmadd_ps(f0, f0, a0);
        a1 = _mm256_fmadd_ps(f1, f1, a1);
        a2 = _mm256_fmadd_ps(f2, f2, a2);
        a3 = _mm256_fmadd_ps(f3, f3, a3);
        f0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 64)));
        f1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 72)));
        f2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 80)));
        f3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 88)));
        a0 = _mm256_fmadd_ps(f0, f0, a0);
        a1 = _mm256_fmadd_ps(f1, f1, a1);
        a2 = _mm256_fmadd_ps(f2, f2, a2);
        a3 = _mm256_fmadd_ps(f3, f3, a3);
        f0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 96)));
        f1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 104)));
        f2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 112)));
        f3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 120)));
        a0 = _mm256_fmadd_ps(f0, f0, a0);
        a1 = _mm256_fmadd_ps(f1, f1, a1);
        a2 = _mm256_fmadd_ps(f2, f2, a2);
        a3 = _mm256_fmadd_ps(f3, f3, a3);
        i += 128;
    }
    while (i + 32 <= n) {
        __m256 f0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i)));
        __m256 f1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 8)));
        __m256 f2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 16)));
        __m256 f3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i + 24)));
        a0 = _mm256_fmadd_ps(f0, f0, a0);
        a1 = _mm256_fmadd_ps(f1, f1, a1);
        a2 = _mm256_fmadd_ps(f2, f2, a2);
        a3 = _mm256_fmadd_ps(f3, f3, a3);
        i += 32;
    }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    while (i + 8 <= n) {
        __m256 f = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i)));
        acc = _mm256_fmadd_ps(f, f, acc);
        i += 8;
    }
    float r = nx_hsum_ps(acc);
    while (i < n) {
        float v = nx_fp16_to_fp32(src[i]);
        r += v * v;
        i += 1;
    }
    return r;
}

NX_TARGET_AVX2 float nx_avx2_dot_bf16(const uint16_t *src, const float *x, size_t n)
{
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    size_t i = 0;
    while (i + 128 <= n) {
        _mm_prefetch((const char *)(src + i + 256), _MM_HINT_T0);
        _mm_prefetch((const char *)(x + i + 256), _MM_HINT_T0);
        __m256 f0 = nx_bf16_ps8(src + i);
        __m256 f1 = nx_bf16_ps8(src + i + 8);
        __m256 f2 = nx_bf16_ps8(src + i + 16);
        __m256 f3 = nx_bf16_ps8(src + i + 24);
        a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + i + 8), a1);
        a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x + i + 16), a2);
        a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x + i + 24), a3);
        f0 = nx_bf16_ps8(src + i + 32);
        f1 = nx_bf16_ps8(src + i + 40);
        f2 = nx_bf16_ps8(src + i + 48);
        f3 = nx_bf16_ps8(src + i + 56);
        a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + i + 32), a0);
        a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + i + 40), a1);
        a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x + i + 48), a2);
        a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x + i + 56), a3);
        f0 = nx_bf16_ps8(src + i + 64);
        f1 = nx_bf16_ps8(src + i + 72);
        f2 = nx_bf16_ps8(src + i + 80);
        f3 = nx_bf16_ps8(src + i + 88);
        a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + i + 64), a0);
        a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + i + 72), a1);
        a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x + i + 80), a2);
        a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x + i + 88), a3);
        f0 = nx_bf16_ps8(src + i + 96);
        f1 = nx_bf16_ps8(src + i + 104);
        f2 = nx_bf16_ps8(src + i + 112);
        f3 = nx_bf16_ps8(src + i + 120);
        a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + i + 96), a0);
        a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + i + 104), a1);
        a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x + i + 112), a2);
        a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x + i + 120), a3);
        i += 128;
    }
    while (i + 32 <= n) {
        __m256 f0 = nx_bf16_ps8(src + i);
        __m256 f1 = nx_bf16_ps8(src + i + 8);
        __m256 f2 = nx_bf16_ps8(src + i + 16);
        __m256 f3 = nx_bf16_ps8(src + i + 24);
        a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + i + 8), a1);
        a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x + i + 16), a2);
        a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x + i + 24), a3);
        i += 32;
    }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    while (i + 8 <= n) {
        __m256 f = nx_bf16_ps8(src + i);
        acc = _mm256_fmadd_ps(f, _mm256_loadu_ps(x + i), acc);
        i += 8;
    }
    float r = nx_hsum_ps(acc);
    while (i < n) {
        r += nx_bf16_to_fp32(src[i]) * x[i];
        i += 1;
    }
    return r;
}

#define NX_DEFINE_DOT_F16_GROUP(G)                                                     \
    NX_TARGET_AVX2 static inline void nx_dot_f16_group_##G(const uint16_t *k, const float *q,          \
                                            size_t dim, float *sc)                       \
    {                                                                                    \
        __m256 a0[G];                                                                    \
        __m256 a1[G];                                                                    \
        size_t i = 0;                                                                    \
        int h;                                                                           \
        for (h = 0; h < (G); ++h) {                                                      \
            a0[h] = _mm256_setzero_ps();                                                 \
            a1[h] = _mm256_setzero_ps();                                                 \
        }                                                                                \
        while (i + 16 <= dim) {                                                          \
            __m256 k0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + i)));      \
            __m256 k1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + i + 8)));  \
            for (h = 0; h < (G); ++h) {                                                  \
                const float *qp = q + (size_t)h * dim + i;                               \
                a0[h] = _mm256_fmadd_ps(k0, _mm256_loadu_ps(qp), a0[h]);                 \
                a1[h] = _mm256_fmadd_ps(k1, _mm256_loadu_ps(qp + 8), a1[h]);             \
            }                                                                            \
            i += 16;                                                                     \
        }                                                                                \
        for (h = 0; h < (G); ++h) {                                                      \
            float s = nx_hsum_ps(_mm256_add_ps(a0[h], a1[h]));                           \
            const float *qp = q + (size_t)h * dim;                                       \
            size_t j;                                                                    \
            for (j = i; j < dim; ++j) {                                                  \
                s += nx_fp16_to_fp32(k[j]) * qp[j];                                      \
            }                                                                            \
            sc[h] = s;                                                                   \
        }                                                                                \
    }

NX_DEFINE_DOT_F16_GROUP(1)
NX_DEFINE_DOT_F16_GROUP(2)
NX_DEFINE_DOT_F16_GROUP(3)
NX_DEFINE_DOT_F16_GROUP(4)
NX_DEFINE_DOT_F16_GROUP(5)
NX_DEFINE_DOT_F16_GROUP(6)
NX_DEFINE_DOT_F16_GROUP(7)
NX_DEFINE_DOT_F16_GROUP(8)

#undef NX_DEFINE_DOT_F16_GROUP

NX_TARGET_AVX2 void nx_avx2_dot_f16_group(const uint16_t *k, const float *q, size_t dim, float *sc, int g)
{
    switch (g) {
    case 1: nx_dot_f16_group_1(k, q, dim, sc); break;
    case 2: nx_dot_f16_group_2(k, q, dim, sc); break;
    case 3: nx_dot_f16_group_3(k, q, dim, sc); break;
    case 4: nx_dot_f16_group_4(k, q, dim, sc); break;
    case 5: nx_dot_f16_group_5(k, q, dim, sc); break;
    case 6: nx_dot_f16_group_6(k, q, dim, sc); break;
    case 7: nx_dot_f16_group_7(k, q, dim, sc); break;
    case 8: nx_dot_f16_group_8(k, q, dim, sc); break;
    default: {
        int h;
        for (h = 0; h < g; ++h) {
            sc[h] = nx_avx2_dot_f16(k, q + (size_t)h * dim, dim);
        }
        break;
    }
    }
}

#define NX_DEFINE_AXPY_F16_GROUP(G)                                                      \
    NX_TARGET_AVX2 static inline void nx_axpy_f16_group_##G(const uint16_t *v, const float *sc,         \
                                             float *out, size_t dim)                     \
    {                                                                                    \
        __m256 w[G];                                                                     \
        size_t i = 0;                                                                    \
        int h;                                                                           \
        for (h = 0; h < (G); ++h) {                                                      \
            w[h] = _mm256_set1_ps(sc[h]);                                                \
        }                                                                                \
        while (i + 8 <= dim) {                                                           \
            __m256 f = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + i)));       \
            for (h = 0; h < (G); ++h) {                                                  \
                float *op = out + (size_t)h * dim + i;                                   \
                __m256 y = _mm256_loadu_ps(op);                                          \
                _mm256_storeu_ps(op, _mm256_fmadd_ps(f, w[h], y));                       \
            }                                                                            \
            i += 8;                                                                      \
        }                                                                                \
        while (i < dim) {                                                                \
            float f = nx_fp16_to_fp32(v[i]);                                             \
            for (h = 0; h < (G); ++h) {                                                  \
                out[(size_t)h * dim + i] += sc[h] * f;                                   \
            }                                                                            \
            i += 1;                                                                      \
        }                                                                                \
    }

NX_DEFINE_AXPY_F16_GROUP(1)
NX_DEFINE_AXPY_F16_GROUP(2)
NX_DEFINE_AXPY_F16_GROUP(3)
NX_DEFINE_AXPY_F16_GROUP(4)
NX_DEFINE_AXPY_F16_GROUP(5)
NX_DEFINE_AXPY_F16_GROUP(6)
NX_DEFINE_AXPY_F16_GROUP(7)
NX_DEFINE_AXPY_F16_GROUP(8)

#undef NX_DEFINE_AXPY_F16_GROUP

NX_TARGET_AVX2 void nx_avx2_axpy_f16_group(const uint16_t *v, const float *sc, float *out, size_t dim, int g)
{
    switch (g) {
    case 1: nx_axpy_f16_group_1(v, sc, out, dim); break;
    case 2: nx_axpy_f16_group_2(v, sc, out, dim); break;
    case 3: nx_axpy_f16_group_3(v, sc, out, dim); break;
    case 4: nx_axpy_f16_group_4(v, sc, out, dim); break;
    case 5: nx_axpy_f16_group_5(v, sc, out, dim); break;
    case 6: nx_axpy_f16_group_6(v, sc, out, dim); break;
    case 7: nx_axpy_f16_group_7(v, sc, out, dim); break;
    case 8: nx_axpy_f16_group_8(v, sc, out, dim); break;
    default: {
        int h;
        for (h = 0; h < g; ++h) {
            nx_avx2_axpy_f16(out + (size_t)h * dim, v, sc[h], dim);
        }
        break;
    }
    }
}

#define NX_DEFINE_DOT_F32_GROUP(G)                                                       \
    NX_TARGET_AVX2 static inline void nx_dot_f32_group_##G(const float *NX_RESTRICT k,   \
                                                           const float *NX_RESTRICT q,   \
                                                           size_t dim,                   \
                                                           float *NX_RESTRICT sc)        \
    {                                                                                    \
        __m256 a0[G], a1[G];                                                             \
        size_t i = 0;                                                                    \
        int h;                                                                           \
        for (h = 0; h < (G); ++h) {                                                      \
            a0[h] = _mm256_setzero_ps();                                                 \
            a1[h] = _mm256_setzero_ps();                                                 \
        }                                                                                \
        while (i + 16 <= dim) {                                                          \
            __m256 k0 = _mm256_loadu_ps(k + i);                                          \
            __m256 k1 = _mm256_loadu_ps(k + i + 8);                                      \
            for (h = 0; h < (G); ++h) {                                                  \
                const float *qp = q + (size_t)h * dim + i;                               \
                a0[h] = _mm256_fmadd_ps(k0, _mm256_loadu_ps(qp), a0[h]);                 \
                a1[h] = _mm256_fmadd_ps(k1, _mm256_loadu_ps(qp + 8), a1[h]);             \
            }                                                                            \
            i += 16;                                                                     \
        }                                                                                \
        for (h = 0; h < (G); ++h) {                                                      \
            float s = nx_hsum_ps(_mm256_add_ps(a0[h], a1[h]));                           \
            const float *qp = q + (size_t)h * dim;                                       \
            size_t j;                                                                    \
            for (j = i; j < dim; ++j) {                                                  \
                s += k[j] * qp[j];                                                       \
            }                                                                            \
            sc[h] = s;                                                                   \
        }                                                                                \
    }

NX_DEFINE_DOT_F32_GROUP(1)
NX_DEFINE_DOT_F32_GROUP(2)
NX_DEFINE_DOT_F32_GROUP(3)
NX_DEFINE_DOT_F32_GROUP(4)
NX_DEFINE_DOT_F32_GROUP(5)
NX_DEFINE_DOT_F32_GROUP(6)
NX_DEFINE_DOT_F32_GROUP(7)
NX_DEFINE_DOT_F32_GROUP(8)
#undef NX_DEFINE_DOT_F32_GROUP

NX_TARGET_AVX2 void nx_avx2_dot_f32_group(const float *k, const float *q, size_t dim, float *sc, int g)
{
    switch (g) {
    case 1: nx_dot_f32_group_1(k, q, dim, sc); break;
    case 2: nx_dot_f32_group_2(k, q, dim, sc); break;
    case 3: nx_dot_f32_group_3(k, q, dim, sc); break;
    case 4: nx_dot_f32_group_4(k, q, dim, sc); break;
    case 5: nx_dot_f32_group_5(k, q, dim, sc); break;
    case 6: nx_dot_f32_group_6(k, q, dim, sc); break;
    case 7: nx_dot_f32_group_7(k, q, dim, sc); break;
    case 8: nx_dot_f32_group_8(k, q, dim, sc); break;
    default: {
        int h;
        for (h = 0; h < g; ++h) {
            sc[h] = nx_avx2_dot_f32(k, q + (size_t)h * dim, dim);
        }
        break;
    }
    }
}

#define NX_DEFINE_AXPY_F32_GROUP(G)                                                      \
    NX_TARGET_AVX2 static inline void nx_axpy_f32_group_##G(const float *NX_RESTRICT v,  \
                                                            const float *NX_RESTRICT sc, \
                                                            float *NX_RESTRICT out,      \
                                                            size_t dim)                  \
    {                                                                                    \
        __m256 w[G];                                                                     \
        size_t i = 0;                                                                    \
        int h;                                                                           \
        for (h = 0; h < (G); ++h) w[h] = _mm256_set1_ps(sc[h]);                          \
        while (i + 8 <= dim) {                                                           \
            __m256 f = _mm256_loadu_ps(v + i);                                           \
            for (h = 0; h < (G); ++h) {                                                  \
                float *op = out + (size_t)h * dim + i;                                   \
                _mm256_storeu_ps(op, _mm256_fmadd_ps(f, w[h], _mm256_loadu_ps(op)));     \
            }                                                                            \
            i += 8;                                                                      \
        }                                                                                \
        while (i < dim) {                                                                \
            float f = v[i];                                                              \
            for (h = 0; h < (G); ++h) out[(size_t)h * dim + i] += sc[h] * f;             \
            i += 1;                                                                      \
        }                                                                                \
    }

NX_DEFINE_AXPY_F32_GROUP(1)
NX_DEFINE_AXPY_F32_GROUP(2)
NX_DEFINE_AXPY_F32_GROUP(3)
NX_DEFINE_AXPY_F32_GROUP(4)
NX_DEFINE_AXPY_F32_GROUP(5)
NX_DEFINE_AXPY_F32_GROUP(6)
NX_DEFINE_AXPY_F32_GROUP(7)
NX_DEFINE_AXPY_F32_GROUP(8)
#undef NX_DEFINE_AXPY_F32_GROUP

NX_TARGET_AVX2 void nx_avx2_axpy_f32_group(const float *v, const float *sc, float *out, size_t dim, int g)
{
    switch (g) {
    case 1: nx_axpy_f32_group_1(v, sc, out, dim); break;
    case 2: nx_axpy_f32_group_2(v, sc, out, dim); break;
    case 3: nx_axpy_f32_group_3(v, sc, out, dim); break;
    case 4: nx_axpy_f32_group_4(v, sc, out, dim); break;
    case 5: nx_axpy_f32_group_5(v, sc, out, dim); break;
    case 6: nx_axpy_f32_group_6(v, sc, out, dim); break;
    case 7: nx_axpy_f32_group_7(v, sc, out, dim); break;
    case 8: nx_axpy_f32_group_8(v, sc, out, dim); break;
    default: {
        int h;
        for (h = 0; h < g; ++h) {
            nx_avx2_axpy_f32(out + (size_t)h * dim, v, sc[h], dim);
        }
        break;
    }
    }
}

#define NX_DEFINE_DOT_I8_GROUP(G)                                                        \
    NX_TARGET_AVX2 static inline void nx_dot_i8_group_##G(const int8_t *NX_RESTRICT k,   \
                                                          float k_scale,                 \
                                                          const float *NX_RESTRICT q,    \
                                                          size_t dim,                    \
                                                          float *NX_RESTRICT sc)         \
    {                                                                                    \
        __m256 a0[G], a1[G];                                                             \
        size_t i = 0;                                                                    \
        int h;                                                                           \
        for (h = 0; h < (G); ++h) {                                                      \
            a0[h] = _mm256_setzero_ps();                                                 \
            a1[h] = _mm256_setzero_ps();                                                 \
        }                                                                                \
        while (i + 16 <= dim) {                                                          \
            __m128i kv = _mm_loadu_si128((const __m128i *)(k + i));                      \
            __m256 k0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(kv));                    \
            __m256 k1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(kv, 8))); \
            for (h = 0; h < (G); ++h) {                                                  \
                const float *qp = q + (size_t)h * dim + i;                               \
                a0[h] = _mm256_fmadd_ps(k0, _mm256_loadu_ps(qp), a0[h]);                 \
                a1[h] = _mm256_fmadd_ps(k1, _mm256_loadu_ps(qp + 8), a1[h]);             \
            }                                                                            \
            i += 16;                                                                     \
        }                                                                                \
        for (h = 0; h < (G); ++h) {                                                      \
            float s = nx_hsum_ps(_mm256_add_ps(a0[h], a1[h]));                           \
            const float *qp = q + (size_t)h * dim;                                       \
            size_t j;                                                                    \
            for (j = i; j < dim; ++j) {                                                  \
                s += (float)k[j] * qp[j];                                                \
            }                                                                            \
            sc[h] = s * k_scale;                                                         \
        }                                                                                \
    }

NX_DEFINE_DOT_I8_GROUP(1)
NX_DEFINE_DOT_I8_GROUP(2)
NX_DEFINE_DOT_I8_GROUP(3)
NX_DEFINE_DOT_I8_GROUP(4)
NX_DEFINE_DOT_I8_GROUP(5)
NX_DEFINE_DOT_I8_GROUP(6)
NX_DEFINE_DOT_I8_GROUP(7)
NX_DEFINE_DOT_I8_GROUP(8)
#undef NX_DEFINE_DOT_I8_GROUP

NX_TARGET_AVX2 void nx_avx2_dot_i8_group(const int8_t *k, float k_scale, const float *q,
                                         size_t dim, float *sc, int g)
{
    switch (g) {
    case 1: nx_dot_i8_group_1(k, k_scale, q, dim, sc); break;
    case 2: nx_dot_i8_group_2(k, k_scale, q, dim, sc); break;
    case 3: nx_dot_i8_group_3(k, k_scale, q, dim, sc); break;
    case 4: nx_dot_i8_group_4(k, k_scale, q, dim, sc); break;
    case 5: nx_dot_i8_group_5(k, k_scale, q, dim, sc); break;
    case 6: nx_dot_i8_group_6(k, k_scale, q, dim, sc); break;
    case 7: nx_dot_i8_group_7(k, k_scale, q, dim, sc); break;
    case 8: nx_dot_i8_group_8(k, k_scale, q, dim, sc); break;
    default: {
        int h;
        for (h = 0; h < g; ++h) {
            const float *qh = q + (size_t)h * dim;
            float acc = 0.0f;
            size_t i;
            for (i = 0; i < dim; ++i) acc += (float)k[i] * qh[i];
            sc[h] = acc * k_scale;
        }
        break;
    }
    }
}

#define NX_DEFINE_AXPY_I8_GROUP(G)                                                       \
    NX_TARGET_AVX2 static inline void nx_axpy_i8_group_##G(const int8_t *NX_RESTRICT v,  \
                                                           float v_scale,                \
                                                           const float *NX_RESTRICT sc,  \
                                                           float *NX_RESTRICT out,       \
                                                           size_t dim)                   \
    {                                                                                    \
        __m256 w[G];                                                                     \
        size_t i = 0;                                                                    \
        int h;                                                                           \
        for (h = 0; h < (G); ++h) w[h] = _mm256_set1_ps(sc[h] * v_scale);                \
        while (i + 8 <= dim) {                                                           \
            __m128i hv = _mm_loadl_epi64((const __m128i *)(v + i));                      \
            __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hv));                     \
            for (h = 0; h < (G); ++h) {                                                  \
                float *op = out + (size_t)h * dim + i;                                   \
                _mm256_storeu_ps(op, _mm256_fmadd_ps(f, w[h], _mm256_loadu_ps(op)));     \
            }                                                                            \
            i += 8;                                                                      \
        }                                                                                \
        while (i < dim) {                                                                \
            float f = (float)v[i] * v_scale;                                             \
            for (h = 0; h < (G); ++h) out[(size_t)h * dim + i] += sc[h] * f;             \
            i += 1;                                                                      \
        }                                                                                \
    }

NX_DEFINE_AXPY_I8_GROUP(1)
NX_DEFINE_AXPY_I8_GROUP(2)
NX_DEFINE_AXPY_I8_GROUP(3)
NX_DEFINE_AXPY_I8_GROUP(4)
NX_DEFINE_AXPY_I8_GROUP(5)
NX_DEFINE_AXPY_I8_GROUP(6)
NX_DEFINE_AXPY_I8_GROUP(7)
NX_DEFINE_AXPY_I8_GROUP(8)
#undef NX_DEFINE_AXPY_I8_GROUP

NX_TARGET_AVX2 void nx_avx2_axpy_i8_group(const int8_t *v, float v_scale, const float *sc,
                                          float *out, size_t dim, int g)
{
    switch (g) {
    case 1: nx_axpy_i8_group_1(v, v_scale, sc, out, dim); break;
    case 2: nx_axpy_i8_group_2(v, v_scale, sc, out, dim); break;
    case 3: nx_axpy_i8_group_3(v, v_scale, sc, out, dim); break;
    case 4: nx_axpy_i8_group_4(v, v_scale, sc, out, dim); break;
    case 5: nx_axpy_i8_group_5(v, v_scale, sc, out, dim); break;
    case 6: nx_axpy_i8_group_6(v, v_scale, sc, out, dim); break;
    case 7: nx_axpy_i8_group_7(v, v_scale, sc, out, dim); break;
    case 8: nx_axpy_i8_group_8(v, v_scale, sc, out, dim); break;
    default: {
        int h;
        for (h = 0; h < g; ++h) {
            float *o = out + (size_t)h * dim;
            float w = sc[h] * v_scale;
            size_t i;
            for (i = 0; i < dim; ++i) o[i] += w * (float)v[i];
        }
        break;
    }
    }
}

#define NX_DEFINE_AXPY_F16_BLOCK(G)                                                      \
    NX_TARGET_AVX2 static inline void nx_axpy_f16_block_##G(                             \
        const uint16_t *NX_RESTRICT v_base, size_t v_stride,                             \
        const float *NX_RESTRICT scores, size_t score_stride, size_t n_keys,             \
        float *NX_RESTRICT out, size_t dim)                                              \
    {                                                                                    \
        size_t d = 0;                                                                    \
        int h;                                                                           \
        while (d + 8 <= dim) {                                                           \
            __m256 acc[G];                                                               \
            size_t k;                                                                    \
            for (h = 0; h < (G); ++h) acc[h] = _mm256_loadu_ps(out + (size_t)h * dim + d); \
            for (k = 0; k < n_keys; ++k) {                                               \
                __m256 vf = _mm256_cvtph_ps(                                             \
                    _mm_loadu_si128((const __m128i *)(v_base + k * v_stride + d)));      \
                for (h = 0; h < (G); ++h) {                                              \
                    acc[h] = _mm256_fmadd_ps(                                            \
                        vf, _mm256_set1_ps(scores[(size_t)h * score_stride + k]), acc[h]); \
                }                                                                        \
            }                                                                            \
            for (h = 0; h < (G); ++h) _mm256_storeu_ps(out + (size_t)h * dim + d, acc[h]); \
            d += 8;                                                                      \
        }                                                                                \
        while (d < dim) {                                                                \
            size_t k;                                                                    \
            for (k = 0; k < n_keys; ++k) {                                               \
                float vf = nx_fp16_to_fp32(v_base[k * v_stride + d]);                    \
                for (h = 0; h < (G); ++h) {                                              \
                    out[(size_t)h * dim + d] += scores[(size_t)h * score_stride + k] * vf; \
                }                                                                        \
            }                                                                            \
            d += 1;                                                                      \
        }                                                                                \
    }

NX_DEFINE_AXPY_F16_BLOCK(1)
NX_DEFINE_AXPY_F16_BLOCK(2)
NX_DEFINE_AXPY_F16_BLOCK(3)
NX_DEFINE_AXPY_F16_BLOCK(4)
NX_DEFINE_AXPY_F16_BLOCK(5)
NX_DEFINE_AXPY_F16_BLOCK(6)
NX_DEFINE_AXPY_F16_BLOCK(7)
NX_DEFINE_AXPY_F16_BLOCK(8)
#undef NX_DEFINE_AXPY_F16_BLOCK

NX_TARGET_AVX2 void nx_avx2_axpy_f16_group_block(const uint16_t *v_base, size_t v_stride,
                                                 const float *scores, size_t score_stride,
                                                 size_t n_keys, float *out, size_t dim, int g)
{
    switch (g) {
    case 1: nx_axpy_f16_block_1(v_base, v_stride, scores, score_stride, n_keys, out, dim); break;
    case 2: nx_axpy_f16_block_2(v_base, v_stride, scores, score_stride, n_keys, out, dim); break;
    case 3: nx_axpy_f16_block_3(v_base, v_stride, scores, score_stride, n_keys, out, dim); break;
    case 4: nx_axpy_f16_block_4(v_base, v_stride, scores, score_stride, n_keys, out, dim); break;
    case 5: nx_axpy_f16_block_5(v_base, v_stride, scores, score_stride, n_keys, out, dim); break;
    case 6: nx_axpy_f16_block_6(v_base, v_stride, scores, score_stride, n_keys, out, dim); break;
    case 7: nx_axpy_f16_block_7(v_base, v_stride, scores, score_stride, n_keys, out, dim); break;
    case 8: nx_axpy_f16_block_8(v_base, v_stride, scores, score_stride, n_keys, out, dim); break;
    default: {
        size_t k;
        for (k = 0; k < n_keys; ++k) {
            int h;
            for (h = 0; h < g; ++h) {
                nx_avx2_axpy_f16(out + (size_t)h * dim, v_base + k * v_stride,
                                 scores[(size_t)h * score_stride + k], dim);
            }
        }
        break;
    }
    }
}

#define NX_DEFINE_AXPY_I8_BLOCK(G)                                                       \
    NX_TARGET_AVX2 static inline void nx_axpy_i8_block_##G(                              \
        const int8_t *NX_RESTRICT v_base, size_t v_stride,                               \
        const float *NX_RESTRICT v_scales, size_t v_scale_stride,                        \
        const float *NX_RESTRICT scores, size_t score_stride, size_t n_keys,             \
        float *NX_RESTRICT out, size_t dim)                                              \
    {                                                                                    \
        size_t d = 0;                                                                    \
        int h;                                                                           \
        while (d + 8 <= dim) {                                                           \
            __m256 acc[G];                                                               \
            size_t k;                                                                    \
            for (h = 0; h < (G); ++h) acc[h] = _mm256_loadu_ps(out + (size_t)h * dim + d); \
            for (k = 0; k < n_keys; ++k) {                                               \
                __m128i hv = _mm_loadl_epi64((const __m128i *)(v_base + k * v_stride + d)); \
                __m256 vf = _mm256_mul_ps(                                               \
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hv)),                        \
                    _mm256_set1_ps(v_scales[k * v_scale_stride]));                       \
                for (h = 0; h < (G); ++h) {                                              \
                    acc[h] = _mm256_fmadd_ps(                                            \
                        vf, _mm256_set1_ps(scores[(size_t)h * score_stride + k]), acc[h]); \
                }                                                                        \
            }                                                                            \
            for (h = 0; h < (G); ++h) _mm256_storeu_ps(out + (size_t)h * dim + d, acc[h]); \
            d += 8;                                                                      \
        }                                                                                \
        while (d < dim) {                                                                \
            size_t k;                                                                    \
            for (k = 0; k < n_keys; ++k) {                                               \
                float vf = (float)v_base[k * v_stride + d] * v_scales[k * v_scale_stride]; \
                for (h = 0; h < (G); ++h) {                                              \
                    out[(size_t)h * dim + d] += scores[(size_t)h * score_stride + k] * vf; \
                }                                                                        \
            }                                                                            \
            d += 1;                                                                      \
        }                                                                                \
    }

NX_DEFINE_AXPY_I8_BLOCK(1)
NX_DEFINE_AXPY_I8_BLOCK(2)
NX_DEFINE_AXPY_I8_BLOCK(3)
NX_DEFINE_AXPY_I8_BLOCK(4)
NX_DEFINE_AXPY_I8_BLOCK(5)
NX_DEFINE_AXPY_I8_BLOCK(6)
NX_DEFINE_AXPY_I8_BLOCK(7)
NX_DEFINE_AXPY_I8_BLOCK(8)
#undef NX_DEFINE_AXPY_I8_BLOCK

NX_TARGET_AVX2 void nx_avx2_axpy_i8_group_block(const int8_t *v_base, size_t v_stride,
                                                const float *v_scales, size_t v_scale_stride,
                                                const float *scores, size_t score_stride,
                                                size_t n_keys, float *out, size_t dim, int g)
{
    switch (g) {
    case 1: nx_axpy_i8_block_1(v_base, v_stride, v_scales, v_scale_stride, scores, score_stride, n_keys, out, dim); break;
    case 2: nx_axpy_i8_block_2(v_base, v_stride, v_scales, v_scale_stride, scores, score_stride, n_keys, out, dim); break;
    case 3: nx_axpy_i8_block_3(v_base, v_stride, v_scales, v_scale_stride, scores, score_stride, n_keys, out, dim); break;
    case 4: nx_axpy_i8_block_4(v_base, v_stride, v_scales, v_scale_stride, scores, score_stride, n_keys, out, dim); break;
    case 5: nx_axpy_i8_block_5(v_base, v_stride, v_scales, v_scale_stride, scores, score_stride, n_keys, out, dim); break;
    case 6: nx_axpy_i8_block_6(v_base, v_stride, v_scales, v_scale_stride, scores, score_stride, n_keys, out, dim); break;
    case 7: nx_axpy_i8_block_7(v_base, v_stride, v_scales, v_scale_stride, scores, score_stride, n_keys, out, dim); break;
    case 8: nx_axpy_i8_block_8(v_base, v_stride, v_scales, v_scale_stride, scores, score_stride, n_keys, out, dim); break;
    default: {
        size_t k;
        for (k = 0; k < n_keys; ++k) {
            float vs = v_scales[k * v_scale_stride];
            int h;
            for (h = 0; h < g; ++h) {
                float w = scores[(size_t)h * score_stride + k] * vs;
                float *o = out + (size_t)h * dim;
                const int8_t *vp = v_base + k * v_stride;
                size_t d;
                for (d = 0; d < dim; ++d) o[d] += w * (float)vp[d];
            }
        }
        break;
    }
    }
}

#define NX_DEFINE_AXPY_F32_BLOCK(G)                                                      \
    NX_TARGET_AVX2 static inline void nx_axpy_f32_block_##G(                             \
        const float *NX_RESTRICT v_base, size_t v_stride,                                \
        const float *NX_RESTRICT scores, size_t score_stride, size_t n_keys,             \
        float *NX_RESTRICT out, size_t dim)                                              \
    {                                                                                    \
        size_t d = 0;                                                                    \
        int h;                                                                           \
        while (d + 8 <= dim) {                                                           \
            __m256 acc[G];                                                               \
            size_t k;                                                                    \
            for (h = 0; h < (G); ++h) acc[h] = _mm256_loadu_ps(out + (size_t)h * dim + d); \
            for (k = 0; k < n_keys; ++k) {                                               \
                __m256 vf = _mm256_loadu_ps(v_base + k * v_stride + d);                  \
                for (h = 0; h < (G); ++h) {                                              \
                    acc[h] = _mm256_fmadd_ps(                                            \
                        vf, _mm256_set1_ps(scores[(size_t)h * score_stride + k]), acc[h]); \
                }                                                                        \
            }                                                                            \
            for (h = 0; h < (G); ++h) _mm256_storeu_ps(out + (size_t)h * dim + d, acc[h]); \
            d += 8;                                                                      \
        }                                                                                \
        while (d < dim) {                                                                \
            size_t k;                                                                    \
            for (k = 0; k < n_keys; ++k) {                                               \
                float vf = v_base[k * v_stride + d];                                     \
                for (h = 0; h < (G); ++h) {                                              \
                    out[(size_t)h * dim + d] += scores[(size_t)h * score_stride + k] * vf; \
                }                                                                        \
            }                                                                            \
            d += 1;                                                                      \
        }                                                                                \
    }

NX_DEFINE_AXPY_F32_BLOCK(1)
NX_DEFINE_AXPY_F32_BLOCK(2)
NX_DEFINE_AXPY_F32_BLOCK(3)
NX_DEFINE_AXPY_F32_BLOCK(4)
NX_DEFINE_AXPY_F32_BLOCK(5)
NX_DEFINE_AXPY_F32_BLOCK(6)
NX_DEFINE_AXPY_F32_BLOCK(7)
NX_DEFINE_AXPY_F32_BLOCK(8)
#undef NX_DEFINE_AXPY_F32_BLOCK

NX_TARGET_AVX2 void nx_avx2_axpy_f32_group_block(const float *v_base, size_t v_stride,
                                                 const float *scores, size_t score_stride,
                                                 size_t n_keys, float *out, size_t dim, int g)
{
    switch (g) {
    case 1: nx_axpy_f32_block_1(v_base, v_stride, scores, score_stride, n_keys, out, dim); break;
    case 2: nx_axpy_f32_block_2(v_base, v_stride, scores, score_stride, n_keys, out, dim); break;
    case 3: nx_axpy_f32_block_3(v_base, v_stride, scores, score_stride, n_keys, out, dim); break;
    case 4: nx_axpy_f32_block_4(v_base, v_stride, scores, score_stride, n_keys, out, dim); break;
    case 5: nx_axpy_f32_block_5(v_base, v_stride, scores, score_stride, n_keys, out, dim); break;
    case 6: nx_axpy_f32_block_6(v_base, v_stride, scores, score_stride, n_keys, out, dim); break;
    case 7: nx_axpy_f32_block_7(v_base, v_stride, scores, score_stride, n_keys, out, dim); break;
    case 8: nx_axpy_f32_block_8(v_base, v_stride, scores, score_stride, n_keys, out, dim); break;
    default: {
        size_t k;
        for (k = 0; k < n_keys; ++k) {
            int h;
            for (h = 0; h < g; ++h) {
                nx_avx2_axpy_f32(out + (size_t)h * dim, v_base + k * v_stride,
                                 scores[(size_t)h * score_stride + k], dim);
            }
        }
        break;
    }
    }
}

NX_TARGET_AVX2 static inline __m256 nx_wht8_avx2(__m256 v, __m256 sgn_all, __m256 sgn_st2, __m256 sgn_st3)
{
    __m256 even = _mm256_moveldup_ps(v);
    __m256 odd = _mm256_movehdup_ps(v);
    v = _mm256_addsub_ps(even, _mm256_xor_ps(odd, sgn_all));
    {
        __m256 lo = _mm256_permute_ps(v, 0x44);
        __m256 hi = _mm256_permute_ps(v, 0xEE);
        v = _mm256_add_ps(lo, _mm256_xor_ps(hi, sgn_st2));
    }
    {
        __m256 lo = _mm256_permute2f128_ps(v, v, 0x00);
        __m256 hi = _mm256_permute2f128_ps(v, v, 0x11);
        v = _mm256_add_ps(lo, _mm256_xor_ps(hi, sgn_st3));
    }
    return v;
}

NX_TARGET_AVX2 void nx_avx2_wht_f32(float *x, size_t n)
{
    const size_t block = n & (~n + 1u);
    if (block <= 1) {
        return;
    }
    if (block < 8) {
        const float scale = 1.0f / sqrtf((float)block);
        size_t base;
        for (base = 0; base + block <= n; base += block) {
            float *chunk = x + base;
            size_t step;
            for (step = 1; step < block; step <<= 1) {
                size_t stride = step << 1;
                size_t i;
                for (i = 0; i < block; i += stride) {
                    size_t j;
                    for (j = 0; j < step; j++) {
                        float a = chunk[i + j];
                        float b = chunk[i + j + step];
                        chunk[i + j] = a + b;
                        chunk[i + j + step] = a - b;
                    }
                }
            }
            {
                size_t i;
                for (i = 0; i < block; i++) chunk[i] *= scale;
            }
        }
        return;
    }
    {
        const __m256 sgn_all = _mm256_set1_ps(-0.0f);
        const __m256 sgn_st2 = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
        const __m256 sgn_st3 = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
        const __m256 vscale = _mm256_set1_ps(1.0f / sqrtf((float)block));
        size_t base;
        for (base = 0; base + block <= n; base += block) {
            float *chunk = x + base;
            size_t i;
            for (i = 0; i < block; i += 8) {
                __m256 v = _mm256_loadu_ps(chunk + i);
                v = nx_wht8_avx2(v, sgn_all, sgn_st2, sgn_st3);
                _mm256_storeu_ps(chunk + i, v);
            }
            {
                size_t step;
                for (step = 8; step < block; step <<= 1) {
                    size_t stride = step << 1;
                    for (i = 0; i < block; i += stride) {
                        size_t j;
                        for (j = 0; j < step; j += 8) {
                            __m256 a = _mm256_loadu_ps(chunk + i + j);
                            __m256 b = _mm256_loadu_ps(chunk + i + j + step);
                            _mm256_storeu_ps(chunk + i + j, _mm256_add_ps(a, b));
                            _mm256_storeu_ps(chunk + i + j + step, _mm256_sub_ps(a, b));
                        }
                    }
                }
            }
            for (i = 0; i < block; i += 8) {
                _mm256_storeu_ps(chunk + i, _mm256_mul_ps(_mm256_loadu_ps(chunk + i), vscale));
            }
        }
    }
}

NX_TARGET_AVX2 void nx_avx2_moe_combine4_f32(float *NX_RESTRICT dst,
                                             const float *NX_RESTRICT s0, float w0,
                                             const float *NX_RESTRICT s1, float w1,
                                             const float *NX_RESTRICT s2, float w2,
                                             const float *NX_RESTRICT s3, float w3, size_t n)
{
    __m256 vw0 = _mm256_set1_ps(w0);
    __m256 vw1 = _mm256_set1_ps(w1);
    __m256 vw2 = _mm256_set1_ps(w2);
    __m256 vw3 = _mm256_set1_ps(w3);
    size_t i = 0;
    while (i + 16 <= n) {
        __m256 y0 = _mm256_loadu_ps(dst + i);
        __m256 y1 = _mm256_loadu_ps(dst + i + 8);
        y0 = _mm256_fmadd_ps(_mm256_loadu_ps(s0 + i), vw0, y0);
        y1 = _mm256_fmadd_ps(_mm256_loadu_ps(s0 + i + 8), vw0, y1);
        y0 = _mm256_fmadd_ps(_mm256_loadu_ps(s1 + i), vw1, y0);
        y1 = _mm256_fmadd_ps(_mm256_loadu_ps(s1 + i + 8), vw1, y1);
        y0 = _mm256_fmadd_ps(_mm256_loadu_ps(s2 + i), vw2, y0);
        y1 = _mm256_fmadd_ps(_mm256_loadu_ps(s2 + i + 8), vw2, y1);
        y0 = _mm256_fmadd_ps(_mm256_loadu_ps(s3 + i), vw3, y0);
        y1 = _mm256_fmadd_ps(_mm256_loadu_ps(s3 + i + 8), vw3, y1);
        _mm256_storeu_ps(dst + i, y0);
        _mm256_storeu_ps(dst + i + 8, y1);
        i += 16;
    }
    while (i + 8 <= n) {
        __m256 y = _mm256_loadu_ps(dst + i);
        y = _mm256_fmadd_ps(_mm256_loadu_ps(s0 + i), vw0, y);
        y = _mm256_fmadd_ps(_mm256_loadu_ps(s1 + i), vw1, y);
        y = _mm256_fmadd_ps(_mm256_loadu_ps(s2 + i), vw2, y);
        y = _mm256_fmadd_ps(_mm256_loadu_ps(s3 + i), vw3, y);
        _mm256_storeu_ps(dst + i, y);
        i += 8;
    }
    while (i < n) {
        dst[i] += w0 * s0[i] + w1 * s1[i] + w2 * s2[i] + w3 * s3[i];
        i += 1;
    }
}

NX_TARGET_AVX2 size_t nx_avx2_argmax_f32(const float *x, size_t n)
{
    if (n == 0) {
        return 0;
    }
    if (n < 16 || n > 0x70000000u) {
        size_t best = 0;
        float bestv = x[0];
        size_t i;
        for (i = 1; i < n; ++i) {
            if (x[i] > bestv) {
                bestv = x[i];
                best = i;
            }
        }
        return best;
    }
    {
        __m256 best_v = _mm256_loadu_ps(x);
        __m256i best_i = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256i cur_i = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
        const __m256i step = _mm256_set1_epi32(8);
        size_t i = 8;
        while (i + 8 <= n) {
            __m256 v = _mm256_loadu_ps(x + i);
            __m256 mask = _mm256_cmp_ps(v, best_v, _CMP_GT_OQ);
            best_v = _mm256_blendv_ps(best_v, v, mask);
            best_i = _mm256_blendv_epi8(best_i, cur_i, _mm256_castps_si256(mask));
            cur_i = _mm256_add_epi32(cur_i, step);
            i += 8;
        }
        {
            float vals[8];
            int32_t idxs[8];
            size_t best;
            float bestv;
            int lane;
            _mm256_storeu_ps(vals, best_v);
            _mm256_storeu_si256((__m256i *)idxs, best_i);
            best = (size_t)idxs[0];
            bestv = vals[0];
            for (lane = 1; lane < 8; ++lane) {
                size_t idx = (size_t)idxs[lane];
                float v = vals[lane];
                if (v > bestv || (v == bestv && idx < best)) {
                    bestv = v;
                    best = idx;
                }
            }
            while (i < n) {
                if (x[i] > bestv) {
                    bestv = x[i];
                    best = i;
                }
                i += 1;
            }
            return best;
        }
    }
}

NX_TARGET_AVX2 void nx_avx2_axpy_f32(float *dst, const float *src, float w, size_t n)
{
    __m256 wv = _mm256_set1_ps(w);
    size_t i = 0;
    while (i + 8 <= n) {
        __m256 y = _mm256_loadu_ps(dst + i);
        __m256 x = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(x, wv, y));
        i += 8;
    }
    while (i < n) {
        dst[i] += w * src[i];
        i += 1;
    }
}

NX_TARGET_AVX2 void nx_avx2_axpy_f16(float *dst, const uint16_t *src, float w, size_t n)
{
    __m256 wv = _mm256_set1_ps(w);
    size_t i = 0;
    while (i + 8 <= n) {
        __m128i hv = _mm_loadu_si128((const __m128i *)(src + i));
        __m256 f = _mm256_cvtph_ps(hv);
        __m256 y = _mm256_loadu_ps(dst + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(f, wv, y));
        i += 8;
    }
    while (i < n) {
        dst[i] += w * nx_fp16_to_fp32(src[i]);
        i += 1;
    }
}

NX_TARGET_AVX2 void nx_avx2_vec_add(float *dst, const float *src, size_t n)
{
    size_t i = 0;
    while (i + 8 <= n) {
        __m256 y = _mm256_loadu_ps(dst + i);
        __m256 x = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(y, x));
        i += 8;
    }
    while (i < n) {
        dst[i] += src[i];
        i += 1;
    }
}

NX_TARGET_AVX2 void nx_avx2_vec_scale(float *dst, float scale, size_t n)
{
    __m256 sv = _mm256_set1_ps(scale);
    size_t i = 0;
    while (i + 8 <= n) {
        __m256 y = _mm256_loadu_ps(dst + i);
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(y, sv));
        i += 8;
    }
    while (i < n) {
        dst[i] *= scale;
        i += 1;
    }
}

NX_TARGET_AVX2 void nx_avx2_rmsnorm_apply(float *out, const float *x, const float *weight, float scale, size_t n)
{
    __m256 sv = _mm256_set1_ps(scale);
    size_t i = 0;
    while (i + 8 <= n) {
        __m256 xv = _mm256_loadu_ps(x + i);
        __m256 wv = _mm256_loadu_ps(weight + i);
        __m256 r = _mm256_mul_ps(_mm256_mul_ps(xv, sv), wv);
        _mm256_storeu_ps(out + i, r);
        i += 8;
    }
    while (i < n) {
        out[i] = x[i] * scale * weight[i];
        i += 1;
    }
}

NX_TARGET_AVX2 void nx_avx2_convert_f16(const uint16_t *src, float *dst, size_t n)
{
    size_t i = 0;
    while (i + 8 <= n) {
        __m128i hv = _mm_loadu_si128((const __m128i *)(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(hv));
        i += 8;
    }
    while (i < n) {
        dst[i] = nx_fp16_to_fp32(src[i]);
        i += 1;
    }
}

NX_TARGET_AVX2 void nx_avx2_convert_bf16(const uint16_t *src, float *dst, size_t n)
{
    size_t i = 0;
    while (i + 8 <= n) {
        __m128i hv = _mm_loadu_si128((const __m128i *)(src + i));
        __m256i v = _mm256_cvtepu16_epi32(hv);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(v, 16)));
        i += 8;
    }
    while (i < n) {
        dst[i] = nx_bf16_to_fp32(src[i]);
        i += 1;
    }
}

NX_TARGET_AVX2 void nx_avx2_convert_i8_scaled(const int8_t *src, float scale, float *dst, size_t n)
{
    __m256 sc = _mm256_set1_ps(scale);
    size_t i = 0;
    while (i + 8 <= n) {
        __m128i v = _mm_loadl_epi64((const __m128i *)(src + i));
        __m256 v32 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(v32, sc));
        i += 8;
    }
    while (i < n) {
        dst[i] = (float)src[i] * scale;
        i += 1;
    }
}

NX_TARGET_AVX2 void nx_avx2_f32_to_f16_bulk(const float *src, uint16_t *dst, size_t n)
{
    size_t i = 0;
    while (i + 8 <= n) {
        __m256 v = _mm256_loadu_ps(src + i);
        __m128i packed = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(dst + i), packed);
        i += 8;
    }
    while (i < n) {
        dst[i] = nx_fp32_to_fp16(src[i]);
        i += 1;
    }
}

NX_TARGET_AVX2 float nx_avx2_quantize_i8(const float *src, int8_t *dst, size_t n)
{
    __m256 vmax = _mm256_setzero_ps();
    size_t i = 0;
    while (i + 8 <= n) {
        __m256 v = _mm256_loadu_ps(src + i);
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v));
        i += 8;
    }
    float max = nx_hmax_ps(vmax);
    while (i < n) {
        float a = fabsf(src[i]);
        if (a > max) {
            max = a;
        }
        i += 1;
    }
    float scale = (max > 1e-8f) ? max / 127.0f : 1.0f;
    float inv = (scale > 1e-8f) ? 1.0f / scale : 0.0f;
    __m256 invv = _mm256_set1_ps(inv);
    i = 0;
    while (i + 8 <= n) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(src + i), invv);
        v = _mm256_round_ps(v, _MM_ROUND_NEAREST);
        __m256i vi = _mm256_cvttps_epi32(v);
        __m128i lo = _mm256_castsi256_si128(vi);
        __m128i hi = _mm256_extracti128_si256(vi, 1);
        __m128i packed = _mm_packs_epi32(lo, hi);
        packed = _mm_packs_epi16(packed, packed);
        _mm_storel_epi64((__m128i *)(dst + i), packed);
        i += 8;
    }
    while (i < n) {
        float r = roundf(src[i] * inv);
        if (r < -127.0f) {
            r = -127.0f;
        } else if (r > 127.0f) {
            r = 127.0f;
        }
        dst[i] = (int8_t)r;
        i += 1;
    }
    return scale;
}

NX_TARGET_AVX2 float nx_avx2_quantize_i16(const float *src, int16_t *dst, size_t n)
{
    __m256 vmax = _mm256_setzero_ps();
    size_t i = 0;
    while (i + 8 <= n) {
        __m256 v = _mm256_loadu_ps(src + i);
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v));
        i += 8;
    }
    float max = nx_hmax_ps(vmax);
    while (i < n) {
        float a = fabsf(src[i]);
        if (a > max) {
            max = a;
        }
        i += 1;
    }
    float scale = (max > 1e-8f) ? max / 32767.0f : 1.0f;
    float inv = (scale > 1e-8f) ? 1.0f / scale : 0.0f;
    __m256 invv = _mm256_set1_ps(inv);
    i = 0;
    while (i + 8 <= n) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(src + i), invv);
        v = _mm256_round_ps(v, _MM_ROUND_NEAREST);
        __m256i vi = _mm256_cvttps_epi32(v);
        __m128i lo = _mm256_castsi256_si128(vi);
        __m128i hi = _mm256_extracti128_si256(vi, 1);
        __m128i packed = _mm_packs_epi32(lo, hi);
        _mm_storeu_si128((__m128i *)(dst + i), packed);
        i += 8;
    }
    while (i < n) {
        float r = roundf(src[i] * inv);
        if (r < -32767.0f) {
            r = -32767.0f;
        } else if (r > 32767.0f) {
            r = 32767.0f;
        }
        dst[i] = (int16_t)r;
        i += 1;
    }
    return scale;
}

NX_TARGET_AVX2 void nx_avx2_softmax(float *x, size_t n)
{
    size_t i = 0;
    __m256 vmax = _mm256_set1_ps(-INFINITY);
    while (i + 8 <= n) {
        vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(x + i));
        i += 8;
    }
    float maxv = nx_hmax_ps(vmax);
    while (i < n) {
        float v = x[i];
        if (v > maxv) {
            maxv = v;
        }
        i += 1;
    }

    __m256 mv = _mm256_set1_ps(maxv);
    __m256 vsum = _mm256_setzero_ps();
    i = 0;
    while (i + 8 <= n) {
        __m256 e = nx_exp_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), mv));
        _mm256_storeu_ps(x + i, e);
        vsum = _mm256_add_ps(vsum, e);
        i += 8;
    }
    float sum = nx_hsum_ps(vsum);
    while (i < n) {
        float e = expf(x[i] - maxv);
        x[i] = e;
        sum += e;
        i += 1;
    }
    if (sum <= 0.0f) {
        return;
    }
    __m256 inv = _mm256_set1_ps(1.0f / sum);
    float invs = 1.0f / sum;
    i = 0;
    while (i + 8 <= n) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), inv));
        i += 8;
    }
    while (i < n) {
        x[i] *= invs;
        i += 1;
    }
}

NX_TARGET_AVX2 void nx_avx2_swiglu(float *gate, const float *up, size_t n)
{
    size_t i = 0;
    while (i + 16 <= n) {
        __m256 g0 = _mm256_loadu_ps(gate + i);
        __m256 g1 = _mm256_loadu_ps(gate + i + 8);
        __m256 u0 = _mm256_loadu_ps(up + i);
        __m256 u1 = _mm256_loadu_ps(up + i + 8);
        __m256 s0 = nx_sigmoid_ps(g0);
        __m256 s1 = nx_sigmoid_ps(g1);
        _mm256_storeu_ps(gate + i, _mm256_mul_ps(_mm256_mul_ps(g0, s0), u0));
        _mm256_storeu_ps(gate + i + 8, _mm256_mul_ps(_mm256_mul_ps(g1, s1), u1));
        i += 16;
    }
    while (i + 8 <= n) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        _mm256_storeu_ps(gate + i, _mm256_mul_ps(_mm256_mul_ps(g, nx_sigmoid_ps(g)), u));
        i += 8;
    }
    while (i < n) {
        float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
        i += 1;
    }
}

NX_TARGET_AVX2 void nx_avx2_silu(float *x, size_t n)
{
    size_t i = 0;
    while (i + 8 <= n) {
        __m256 v = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(x + i, _mm256_mul_ps(v, nx_sigmoid_ps(v)));
        i += 8;
    }
    while (i < n) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
        i += 1;
    }
}

NX_TARGET_AVX2 void nx_avx2_rope_apply(float *vec, size_t head_dim, const float *cos_tab, const float *sin_tab)
{
    size_t half = head_dim / 2;
    size_t i = 0;
    while (i + 8 <= half) {
        __m256 a = _mm256_loadu_ps(vec + i);
        __m256 b = _mm256_loadu_ps(vec + i + half);
        __m256 c = _mm256_loadu_ps(cos_tab + i);
        __m256 s = _mm256_loadu_ps(sin_tab + i);
        __m256 a2 = _mm256_fmsub_ps(a, c, _mm256_mul_ps(b, s));
        __m256 b2 = _mm256_fmadd_ps(a, s, _mm256_mul_ps(b, c));
        _mm256_storeu_ps(vec + i, a2);
        _mm256_storeu_ps(vec + i + half, b2);
        i += 8;
    }
    while (i < half) {
        float a = vec[i];
        float b = vec[i + half];
        float c = cos_tab[i];
        float s = sin_tab[i];
        vec[i] = a * c - b * s;
        vec[i + half] = b * c + a * s;
        i += 1;
    }
}

