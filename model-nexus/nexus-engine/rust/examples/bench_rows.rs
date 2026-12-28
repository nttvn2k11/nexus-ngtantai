use nexus::core::dtype::DType;
use nexus::core::simd;
use nexus::platform::{time_now, Pool};

#[derive(Clone, Copy)]
struct Args {
    data: *const u8,
    row_bytes: usize,
    cols: usize,
    rows: usize,
    xq: *const i16,
    sx: *const f32,
    y: *mut f32,
    variant: u32,
}

#[target_feature(enable = "avx2")]
unsafe fn read_row(p: *const u8, bytes: usize) -> u64 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 32 <= bytes {
        acc = _mm256_add_epi64(acc, _mm256_loadu_si256(p.add(i) as *const __m256i));
        i += 32;
    }
    let mut buf = [0u64; 4];
    std::ptr::write_unaligned(buf.as_mut_ptr() as *mut __m256i, acc);
    buf[0] ^ buf[1] ^ buf[2] ^ buf[3]
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4_0_rows_i16<const R: usize>(
    src: *const u8,
    xq: *const i16,
    sx: *const f32,
    cols: usize,
    y: *mut f32,
    y_stride: usize,
    t0: usize,
) {
    use std::arch::x86_64::*;
    let m4 = _mm_set1_epi8(0x0F);
    let v8 = _mm256_set1_epi16(8);
    let mut acc = [_mm256_setzero_ps(); R];
    let mut off = 0usize;
    let stride = cols / 32 * 18;
    let mut p = src;
    while off < cols {
        let x0 = _mm256_loadu_si256(xq.add(off) as *const __m256i);
        let x1 = _mm256_loadu_si256(xq.add(off + 16) as *const __m256i);
        let mut r = 0usize;
        while r < R {
            let q = p.add(r * stride);
            let dv = _mm256_cvtph_ps(_mm_set1_epi16(std::ptr::read_unaligned(q as *const u16) as i16));
            let qs = _mm_loadu_si128(q.add(2) as *const __m128i);
            let lo = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(qs, m4)), v8);
            let hi = _mm256_sub_epi16(
                _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(qs, 4), m4)),
                v8,
            );
            let m0 = _mm256_madd_epi16(lo, x0);
            let m1 = _mm256_madd_epi16(hi, x1);
            acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m0), dv, acc[r]);
            acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m1), dv, acc[r]);
            r += 1;
        }
        off += 32;
        p = p.add(18);
    }
    let _ = (t0, y_stride);
    let mut r = 0usize;
    while r < R {
        *y.add(r) = hsum(acc[r]) * *sx;
        r += 1;
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4_0_rows_spread_i16(
    src: *const u8,
    row_bytes: usize,
    spread: usize,
    xq: *const i16,
    sx: *const f32,
    cols: usize,
    y: *mut f32,
) {
    use std::arch::x86_64::*;
    let m4 = _mm_set1_epi8(0x0F);
    let v8 = _mm256_set1_epi16(8);
    let mut acc = [_mm256_setzero_ps(); 8];
    let mut off = 0usize;
    let mut p = src;
    while off < cols {
        let x0 = _mm256_loadu_si256(xq.add(off) as *const __m256i);
        let x1 = _mm256_loadu_si256(xq.add(off + 16) as *const __m256i);
        let mut r = 0usize;
        while r < 8 {
            let q = p.add(r * spread * row_bytes);
            let dv = _mm256_cvtph_ps(_mm_set1_epi16(std::ptr::read_unaligned(q as *const u16) as i16));
            let qs = _mm_loadu_si128(q.add(2) as *const __m128i);
            let lo = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(qs, m4)), v8);
            let hi = _mm256_sub_epi16(
                _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(qs, 4), m4)),
                v8,
            );
            let m0 = _mm256_madd_epi16(lo, x0);
            let m1 = _mm256_madd_epi16(hi, x1);
            acc[r] = _mm256_fmadd_ps(_mm256_cvtsepi32_ps_fix(m0), dv, acc[r]);
            acc[r] = _mm256_fmadd_ps(_mm256_cvtsepi32_ps_fix(m1), dv, acc[r]);
            r += 1;
        }
        off += 32;
        p = p.add(18);
    }
    let mut r = 0usize;
    while r < 8 {
        *y.add(r) = hsum(acc[r]) * *sx;
        r += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn _mm256_cvtsepi32_ps_fix(v: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256 {
    std::arch::x86_64::_mm256_cvtepi32_ps(v)
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn hsum(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let sh = _mm_movehdup_ps(s);
    let s = _mm_add_ps(s, sh);
    let sh2 = _mm_movehl_ps(sh, s);
    _mm_cvtss_f32(_mm_add_ss(s, sh2))
}

unsafe fn worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const Args);
    let chunk = a.rows / nthreads;
    let start = tid * chunk;
    let end = if tid + 1 == nthreads { a.rows } else { start + chunk };
    match a.variant {
        0 => {
            let mut acc = 0u64;
            for r in start..end {
                acc ^= read_row(a.data.add(r * a.row_bytes), a.row_bytes);
            }
            *a.y.add(start) = acc as f32;
        }
        1 => {
            for r in start..end {
                *a.y.add(r) = simd::quant_row_dot(
                    DType::Q4_0,
                    a.data.add(r * a.row_bytes),
                    a.xq as *const i16 as *const f32,
                    a.cols,
                );
            }
        }
        5 => {
            let mut acc = 0u64;
            let mut r = start;
            while r + 4 <= end {
                let p = a.data.add(r * a.row_bytes);
                for c in 0..a.row_bytes / 32 {
                    unsafe {
                        use std::arch::x86_64::*;
                        let mut v = _mm256_setzero_si256();
                        v = _mm256_add_epi64(v, _mm256_loadu_si256(p.add(c * 32) as *const __m256i));
                        v = _mm256_add_epi64(v, _mm256_loadu_si256(p.add(a.row_bytes + c * 32) as *const __m256i));
                        v = _mm256_add_epi64(v, _mm256_loadu_si256(p.add(2 * a.row_bytes + c * 32) as *const __m256i));
                        v = _mm256_add_epi64(v, _mm256_loadu_si256(p.add(3 * a.row_bytes + c * 32) as *const __m256i));
                        let mut buf = [0u64; 4];
                        std::ptr::write_unaligned(buf.as_mut_ptr() as *mut __m256i, v);
                        acc ^= buf[0] ^ buf[1] ^ buf[2] ^ buf[3];
                    }
                }
                r += 4;
            }
            *a.y.add(start) = acc as f32;
        }
        7 => {
            let span = (end - start) / 8;
            if span > 0 {
                q4_0_rows_spread_i16(
                    a.data.add(start * a.row_bytes),
                    a.row_bytes,
                    span,
                    a.xq,
                    a.sx,
                    a.cols,
                    a.y.add(start),
                );
            }
        }
        2 | 3 | 4 | 6 => {
            let (rows_per, mut r) = match a.variant {
                2 => (1usize, start),
                3 => (2usize, start),
                4 => (4usize, start),
                _ => (8usize, start),
            };
            while r < end {
                let n = usize::min(rows_per, end - r);
                match (rows_per, n) {
                    (1, _) => simd::quant_row_dot_multi_i16(
                        DType::Q4_0, a.data.add(r * a.row_bytes), a.xq, a.sx, 1, a.cols,
                        a.y.add(r), a.rows, false,
                    ),
                    (2, 2) => q4_0_rows_i16::<2>(
                        a.data.add(r * a.row_bytes), a.xq, a.sx, a.cols, a.y.add(r), a.rows, 0,
                    ),
                    (2, 1) => q4_0_rows_i16::<1>(
                        a.data.add(r * a.row_bytes), a.xq, a.sx, a.cols, a.y.add(r), a.rows, 0,
                    ),
                    (4, 4) => q4_0_rows_i16::<4>(
                        a.data.add(r * a.row_bytes), a.xq, a.sx, a.cols, a.y.add(r), a.rows, 0,
                    ),
                    (8, 8) => q4_0_rows_i16::<8>(
                        a.data.add(r * a.row_bytes), a.xq, a.sx, a.cols, a.y.add(r), a.rows, 0,
                    ),
                    (4, n) | (8, n) => {
                        simd::quant_row_dot_multi_i16(
                            DType::Q4_0, a.data.add(r * a.row_bytes), a.xq, a.sx, 1, a.cols,
                            a.y.add(r), a.rows, false,
                        );
                        let _ = n;
                    }
                    _ => unreachable!(),
                }
                r += n;
            }
        }
        _ => unreachable!(),
    }
}

fn main() {
    let threads: i32 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(8);
    let mib: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(256);
    let cols = 2560usize;
    let row_bytes = cols / 32 * 18;
    let rows = (mib * 1024 * 1024) / row_bytes * 4 / 4;
    let rows = rows - rows % 4;

    let mut w = vec![0u8; rows * row_bytes];
    let mut state = 0x1234_5678u64;
    for b in w.iter_mut() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        *b = (state >> 33) as u8;
    }
    for r in 0..rows {
        for c in 0..cols / 32 {
            let p = r * row_bytes + c * 18;
            w[p] = 0x00;
            w[p + 1] = 0x3C;
        }
    }
    let mut x = vec![0.0f32; cols];
    for (i, v) in x.iter_mut().enumerate() {
        *v = (i % 17) as f32 / 17.0 - 0.5;
    }
    let mut xq = vec![0i16; cols];
    let sx = unsafe { nexus::core::kernels::quantize_i16(x.as_ptr(), xq.as_mut_ptr(), cols) };
    let mut y = vec![0.0f32; rows];

    let base = Args {
        data: w.as_ptr(),
        row_bytes,
        cols,
        rows,
        xq: xq.as_ptr(),
        sx: &sx as *const f32,
        y: y.as_mut_ptr(),
        variant: 0,
    };
    let pool = Pool::create(threads).unwrap();
    let bytes = (rows * row_bytes) as f64;
    println!("rows={} threads={} matrix={:.0} MiB", rows, threads, bytes / 1048576.0);
    for (variant, name) in [
        (0u32, "read"),
        (5, "read x4"),
        (2, "i16 x1"),
        (3, "i16 x2"),
        (4, "i16 x4"),
        (6, "i16 x8"),
        (7, "i16 spread8"),
    ] {
        let args = Args { variant, ..base };
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = time_now();
            unsafe { pool.parallel(worker, &args as *const Args as *const u8) };
            let dt = time_now() - t;
            if dt < best {
                best = dt;
            }
        }
        println!("  {:<8} best={:.4}s -> {:.2} GB/s (y0={:.3})", name, best, bytes / best / 1e9, y[0]);
    }
}
