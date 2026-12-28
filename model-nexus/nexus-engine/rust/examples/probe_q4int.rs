use nexus::core::dtype::DType;
use nexus::core::simd::{has_quant_kernel, quant_row_dot};
use std::arch::x86_64::*;
use std::time::Instant;

#[inline]
unsafe fn hsum_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let sh = _mm_movehdup_ps(s);
    let s = _mm_add_ps(s, sh);
    let sh2 = _mm_movehl_ps(sh, s);
    let s = _mm_add_ss(s, sh2);
    _mm_cvtss_f32(s)
}
#[inline]
unsafe fn hsum_i32(v: __m256i) -> i32 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let s = _mm_add_epi32(lo, hi);
    let sh = _mm_shuffle_epi32(s, 0b1110);
    let s = _mm_add_epi32(s, sh);
    let sh2 = _mm_shuffle_epi32(s, 0b1111);
    let s = _mm_add_epi32(s, sh2);
    _mm_cvtsi128_si32(s)
}
#[inline]
unsafe fn f16(h: u16) -> f32 {
    let s = ((h as u32) & 0x8000) << 16;
    let e = ((h >> 10) & 31) as i32;
    let m = (h as u32) & 0x3ff;
    f32::from_bits(if e == 0 {
        if m == 0 {
            s
        } else {
            let mut mm = m;
            let mut ee = e;
            while mm & 0x400 == 0 {
                mm <<= 1;
                ee -= 1;
            }
            s | (((ee + 112) as u32) << 23) | ((mm & 0x3ff) << 13)
        }
    } else {
        s | (((e + 112) as u32) << 23) | (m << 13)
    })
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32_direct(src: *const u8, x: *const f32, n: usize) -> f32 {
    let m4 = _mm_set1_epi8(0x0F);
    let v8 = _mm256_set1_ps(8.0);
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    let (mut off, mut p) = (0usize, src);
    while off < n {
        let d = _mm256_cvtph_ps(_mm_set1_epi16(
            std::ptr::read_unaligned(p as *const u16) as i16
        ));
        let qs = _mm_loadu_si128(p.add(2) as *const __m128i);
        let lo8 = _mm_and_si128(qs, m4);
        let hi8 = _mm_and_si128(_mm_srli_epi16(qs, 4), m4);
        let cv = |v: __m128i| -> __m256 {
            _mm256_mul_ps(
                _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v)), v8),
                d,
            )
        };
        let q0 = cv(lo8);
        let q1 = cv(_mm_srli_si128(lo8, 8));
        let q2 = cv(hi8);
        let q3 = cv(_mm_srli_si128(hi8, 8));
        let xb = x.add(off);
        a0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(xb), a0);
        a1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xb.add(8)), a1);
        a2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb.add(16)), a2);
        a3 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb.add(24)), a3);
        off += 32;
        p = p.add(18);
    }
    hsum_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_int(src: *const u8, xq: *const u8, xscale: *const f32, n: usize) -> f32 {
    let m4 = _mm256_set1_epi8(0x0F);
    let bias = _mm256_set1_epi8(8);
    let mut total = 0.0f32;
    let (mut off, mut p, mut b) = (0usize, src, 0usize);
    while off < n {
        let dbits = std::ptr::read_unaligned(p as *const u16);
        let qs = _mm_loadu_si128(p.add(2) as *const __m128i);
        let qb = _mm256_and_si256(_mm256_srli_epi16(_mm256_castsi128_si256(qs), 4), m4);
        let qa = _mm256_and_si256(_mm256_castsi128_si256(qs), m4);
        let qbytes = _mm256_inserti128_si256(qa, _mm256_castsi256_si128(qb), 1);
        let qsigned = _mm256_sub_epi8(qbytes, bias);
        let q0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(qsigned));
        let q1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(qsigned, 1));
        let xqv = _mm256_loadu_si256(xq.add(off) as *const __m256i);
        let x0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(xqv));
        let x1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(xqv, 1));
        let s0 = _mm256_madd_epi16(q0, x0);
        let s1 = _mm256_madd_epi16(q1, x1);
        let raw = hsum_i32(_mm256_add_epi32(s0, s1));
        total += f16(dbits) * *xscale.add(b) * raw as f32;
        off += 32;
        p = p.add(18);
        b += 1;
    }
    total
}

fn main() {
    assert!(has_quant_kernel(DType::Q4_0));
    let cols = 2560usize;
    let rows = 2338usize;
    let reps = 40usize;
    let rb = cols / 32 * 18;
    let mut w = vec![0u8; rb * rows];
    let mut st = 0x12345678u64;
    for b in w.iter_mut() {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
        *b = (st >> 33) as u8;
    }
    for r in 0..rows {
        for c in 0..cols / 32 {
            let p = r * rb + c * 18;
            w[p] = 0;
            w[p + 1] = 0x3C;
        }
    }
    let mut x = vec![0.0f32; cols];
    for (i, v) in x.iter_mut().enumerate() {
        *v = (i % 17) as f32 / 17.0 - 0.5;
    }
    let nb = cols / 32;
    let mut xq = vec![0u8; cols];
    let mut xs = vec![0f32; nb];
    for b in 0..nb {
        let mx = x[b * 32..(b + 1) * 32]
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max);
        let scale = if mx > 0.0 { mx / 127.0 } else { 1.0 };
        xs[b] = scale;
        for i in 0..32 {
            xq[b * 32 + i] = (x[b * 32 + i] / scale).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
    let mut y0 = vec![0f32; rows];
    let mut y1 = vec![0f32; rows];
    let mut maxabs = 0f64;
    let mut l1 = 0f64;
    for r in 0..rows {
        unsafe {
            y0[r] = quant_row_dot(DType::Q4_0, w.as_ptr().add(r * rb), x.as_ptr(), cols);
            y1[r] = dot_int(w.as_ptr().add(r * rb), xq.as_ptr(), xs.as_ptr(), cols);
        }
        maxabs = maxabs.max((y0[r] - y1[r]).abs() as f64);
        l1 += y0[r].abs() as f64;
    }
    println!(
        "max abs diff={:.4e}, sum|y0|={:.1}, rel={:.4e}",
        maxabs,
        l1,
        maxabs / l1
    );
    let mut sink = 0f32;
    for (name, mode) in [
        ("f32dispatch", 0u8),
        ("f32direct", 1),
        ("int8", 2),
        ("f32dispatch", 0),
        ("f32direct", 1),
        ("int8", 2),
    ] {
        let mut total = 0.0f64;
        for _ in 0..reps {
            let t = Instant::now();
            unsafe {
                for r in 0..rows {
                    match mode {
                        0 => {
                            y0[r] = quant_row_dot(
                                DType::Q4_0,
                                w.as_ptr().add(r * rb),
                                x.as_ptr(),
                                cols,
                            );
                            sink += y0[r];
                        }
                        1 => {
                            y0[r] = dot_f32_direct(w.as_ptr().add(r * rb), x.as_ptr(), cols);
                            sink += y0[r];
                        }
                        _ => {
                            y1[r] = dot_int(w.as_ptr().add(r * rb), xq.as_ptr(), xs.as_ptr(), cols);
                            sink += y1[r];
                        }
                    }
                }
            }
            total += t.elapsed().as_secs_f64();
        }
        println!(
            "{}: {:.3} Gweights/s",
            name,
            (rows * cols * reps) as f64 / total / 1e9
        );
    }
    println!("sink={:.3}", sink);
}
