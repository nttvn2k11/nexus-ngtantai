use nexus::core::dtype::DType;
use nexus::core::kernels;
use nexus::core::simd;
use nexus::platform::{time_now, Pool};

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4_0_pairs_i16<const P: usize>(
    src: *const u8,
    xp: *const i16,
    sx: *const f32,
    cols: usize,
    y: *mut f32,
    y_stride: usize,
) {
    use std::arch::x86_64::*;
    let m4 = _mm_set1_epi8(0x0F);
    let v8 = _mm256_set1_epi16(8);
    let mut acc = [_mm256_setzero_ps(); P];
    let mut off = 0usize;
    let mut p = src;
    while off < cols {
        let dv = _mm256_cvtph_ps(_mm_set1_epi16(
            std::ptr::read_unaligned(p as *const u16) as i16,
        ));
        let qs = _mm_loadu_si128(p.add(2) as *const __m128i);
        let lo = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(qs, m4)), v8);
        let hi = _mm256_sub_epi16(
            _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(qs, 4), m4)),
            v8,
        );
        let l0 = _mm256_permute2x128_si256(lo, lo, 0x00);
        let l1 = _mm256_permute2x128_si256(lo, lo, 0x11);
        let h0 = _mm256_permute2x128_si256(hi, hi, 0x00);
        let h1 = _mm256_permute2x128_si256(hi, hi, 0x11);
        let mut b = 0usize;
        while b < P {
            let base = xp.add(b * cols * 2 + off * 2);
            let m0 = _mm256_madd_epi16(l0, _mm256_loadu_si256(base as *const __m256i));
            let m1 = _mm256_madd_epi16(l1, _mm256_loadu_si256(base.add(16) as *const __m256i));
            let m2 = _mm256_madd_epi16(h0, _mm256_loadu_si256(base.add(32) as *const __m256i));
            let m3 = _mm256_madd_epi16(h1, _mm256_loadu_si256(base.add(48) as *const __m256i));
            let m = _mm256_add_epi32(_mm256_add_epi32(m0, m1), _mm256_add_epi32(m2, m3));
            acc[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(m), dv, acc[b]);
            b += 1;
        }
        off += 32;
        p = p.add(18);
    }
    let mut b = 0usize;
    while b < P {
        let lo128 = _mm256_castps256_ps128(acc[b]);
        let hi128 = _mm256_extractf128_ps(acc[b], 1);
        let sa = hsum128(lo128) * *sx.add(2 * b);
        let sb = hsum128(hi128) * *sx.add(2 * b + 1);
        *y.add((2 * b) * y_stride) = sa;
        *y.add((2 * b + 1) * y_stride) = sb;
        b += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn hsum128(v: std::arch::x86_64::__m128) -> f32 {
    use std::arch::x86_64::*;
    let sh = _mm_movehdup_ps(v);
    let s = _mm_add_ps(v, sh);
    let sh2 = _mm_movehl_ps(sh, s);
    _mm_cvtss_f32(_mm_add_ss(s, sh2))
}

#[derive(Clone, Copy)]
struct Args {
    w: *const u8,
    rows: usize,
    row_bytes: usize,
    cols: usize,
    x: *const f32,
    xq: *const i16,
    xp: *const i16,
    sx: *const f32,
    y: *mut f32,
    nt: usize,
    variant: u32,
    spread: bool,
}


unsafe fn worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const Args);
    let (start, end, base) = if a.spread {
        let per = (a.rows / nthreads) & !7;
        (0, a.rows, a.w.add(tid * per * a.row_bytes))
    } else {
        let chunk = a.rows / nthreads;
        let start = tid * chunk;
        let end = if tid + 1 == nthreads { a.rows } else { start + chunk };
        (start, end, a.w)
    };
    for r in start..end {
        let row = base.add(r * a.row_bytes);
        let yr = if a.spread { a.y.add(tid * a.rows + r) } else { a.y.add(r) };
        match a.variant {
            0 => simd::quant_row_dot_multi(DType::Q4_0, row, a.x, a.nt, a.cols, yr, a.rows),
            1 => simd::quant_row_dot_multi_i16(
                DType::Q4_0, row, a.xq, a.sx, a.nt, a.cols, yr, a.rows, false,
            ),
            3 => simd::quant_pairs_i16(
                DType::Q4_0,
                row,
                a.xp,
                a.cols * 2,
                a.xq,
                a.sx,
                a.nt / 2,
                a.cols,
                yr,
                a.rows,
                false,
            ),
            _ => match a.nt / 2 {
                1 => q4_0_pairs_i16::<1>(row, a.xp, a.sx, a.cols, yr, a.rows),
                2 => q4_0_pairs_i16::<2>(row, a.xp, a.sx, a.cols, yr, a.rows),
                3 => q4_0_pairs_i16::<3>(row, a.xp, a.sx, a.cols, yr, a.rows),
                4 => q4_0_pairs_i16::<4>(row, a.xp, a.sx, a.cols, yr, a.rows),
                5 => q4_0_pairs_i16::<5>(row, a.xp, a.sx, a.cols, yr, a.rows),
                6 => q4_0_pairs_i16::<6>(row, a.xp, a.sx, a.cols, yr, a.rows),
                7 => q4_0_pairs_i16::<7>(row, a.xp, a.sx, a.cols, yr, a.rows),
                _ => q4_0_pairs_i16::<8>(row, a.xp, a.sx, a.cols, yr, a.rows),
            },
        }
    }
}

fn main() {
    let threads: i32 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(8);
    let mib: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(27);
    let nt: usize = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    let spread = std::env::args().nth(4).map(|s| s == "spread").unwrap_or(false);
    let cols = 2560usize;
    let row_bytes = cols / 32 * 18;
    let tensors = if spread { threads as usize } else { 1 };
    let rows = (mib * 1024 * 1024) / row_bytes;
    let rows = if spread { rows / 8 * 8 } else { rows };

    let mut w = vec![0u8; rows * row_bytes * tensors];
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

    let mut x = vec![0.0f32; nt * cols];
    for (i, v) in x.iter_mut().enumerate() {
        *v = (i % 17) as f32 / 17.0 - 0.5;
    }
    let mut xq = vec![0i16; nt * cols];
    let mut sx = vec![0.0f32; nt];
    unsafe {
        for t in 0..nt {
            sx[t] = kernels::quantize_i16(
                x.as_ptr().add(t * cols),
                xq.as_mut_ptr().add(t * cols),
                cols,
            );
        }
    }
    let mut y = vec![0.0f32; nt * rows * tensors];

    let pairs = nt / 2;
    let mut xp = vec![0i16; pairs * cols * 2];
    for b in 0..pairs {
        let mut off = 0usize;
        while off < cols {
            let dst = &mut xp[b * cols * 2 + off * 2..b * cols * 2 + off * 2 + 64];
            let a = &xq[(2 * b) * cols + off..(2 * b) * cols + off + 32];
            let c = &xq[(2 * b + 1) * cols + off..(2 * b + 1) * cols + off + 32];
            dst[0..8].copy_from_slice(&a[0..8]);
            dst[8..16].copy_from_slice(&c[0..8]);
            dst[16..24].copy_from_slice(&a[8..16]);
            dst[24..32].copy_from_slice(&c[8..16]);
            dst[32..40].copy_from_slice(&a[16..24]);
            dst[40..48].copy_from_slice(&c[16..24]);
            dst[48..56].copy_from_slice(&a[24..32]);
            dst[56..64].copy_from_slice(&c[24..32]);
            off += 32;
        }
    }

    let base = Args {
        w: w.as_ptr(),
        rows,
        row_bytes,
        cols,
        x: x.as_ptr(),
        xq: xq.as_ptr(),
        xp: xp.as_ptr(),
        sx: sx.as_ptr(),
        y: y.as_mut_ptr(),
        nt,
        variant: 0,
        spread,
    };
    let pool = Pool::create(threads).unwrap();
    let bytes = (rows * row_bytes * tensors) as f64;
    let macs = (rows * cols * nt * tensors) as f64;
    println!(
        "matrix={:.1} MiB x {} rows={} nt={} threads={} spread={}",
        bytes / 1048576.0,
        tensors,
        rows,
        nt,
        threads,
        spread
    );
    for (name, variant) in [
        ("f32 tile", 0u32),
        ("i16 tile", 1),
        ("i16 pair", 2),
        ("engine", 3),
    ] {
        if variant == 3 && nt < 2 {
            continue;
        }
        if variant == 2 && nt % 2 != 0 {
            continue;
        }
        let args = Args { variant, ..base };
        let passes = ((nt + 7) / 8) as f64;
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = time_now();
            unsafe { pool.parallel(worker, &args as *const Args as *const u8) };
            let dt = time_now() - t;
            if dt < best {
                best = dt;
            }
        }
        let read = bytes * passes;
        println!(
            "  {:<9} best={:.4}s -> {:.2} GB/s read, {:.1} GMAC/s ({:.1} GFLOP/s)  y0={:.3}",
            name,
            best,
            read / best / 1e9,
            macs / best / 1e9,
            macs * 2.0 / best / 1e9,
            y[0]
        );
    }
}
