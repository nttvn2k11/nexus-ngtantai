use std::arch::x86_64::*;
use std::time::Instant;

use nexus::core::dtype::DType;
use nexus::core::simd;
use nexus::gguf::gguf::Gguf;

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
unsafe fn get_scale_min_k4(j: usize, q: *const u8) -> (u8, u8) {
    if j < 4 {
        (*q.add(j) & 63, *q.add(j + 4) & 63)
    } else {
        let d = (*q.add(j + 4) & 0x0F) | ((*q.add(j - 4) >> 6) << 4);
        let m = ((*q.add(j + 4) >> 4) & 0x0F) | ((*q.add(j) >> 6) << 4);
        (d, m)
    }
}

#[inline]
unsafe fn hmax_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_max_ps(lo, hi);
    let sh = _mm_movehdup_ps(s);
    let s = _mm_max_ps(s, sh);
    let sh2 = _mm_movehl_ps(sh, s);
    let s = _mm_max_ss(s, sh2);
    _mm_cvtss_f32(s)
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn ref_quantize_i16(src: *const f32, dst: *mut i16, n: usize) -> f32 {
    let mut vmax = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(src.add(i));
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(_mm256_set1_ps(-0.0), v));
        i += 8;
    }
    let mut max = hmax_ps(vmax);
    while i < n {
        let a = *src.add(i);
        if a.abs() > max {
            max = a.abs();
        }
        i += 1;
    }
    let scale = if max > 1e-8 { max / 32767.0 } else { 1.0 };
    let inv = if scale > 1e-8 { 1.0 / scale } else { 0.0 };
    let invv = _mm256_set1_ps(inv);
    i = 0;
    while i + 8 <= n {
        let v = _mm256_mul_ps(_mm256_loadu_ps(src.add(i)), invv);
        let v = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT }>(v);
        let vi = _mm256_cvttps_epi32(v);
        let lo = _mm256_castsi256_si128(vi);
        let hi = _mm256_extracti128_si256(vi, 1);
        let packed = _mm_packs_epi32(lo, hi);
        _mm_storeu_si128(dst.add(i) as *mut __m128i, packed);
        i += 8;
    }
    while i < n {
        *dst.add(i) = (*src.add(i) * inv).round().clamp(-32767.0, 32767.0) as i16;
        i += 1;
    }
    scale
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn ref_q4_k_rows_i16<const R: usize>(
    src: *const u8,
    row_bytes: usize,
    xq: *const i16,
    scale: f32,
    cols: usize,
    y: *mut f32,
    accumulate: bool,
) {
    let m4 = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); R];
    let mut off = 0usize;
    let mut p = src;
    while off < cols {
        let mut dvr = [_mm256_setzero_ps(); R];
        let mut dmvr = [_mm256_setzero_ps(); R];
        let mut r = 0usize;
        while r < R {
            let q = p.add(r * row_bytes);
            dvr[r] = _mm256_cvtph_ps(_mm_set1_epi16(
                std::ptr::read_unaligned(q as *const u16) as i16,
            ));
            dmvr[r] = _mm256_cvtph_ps(_mm_set1_epi16(
                std::ptr::read_unaligned(q.add(2) as *const u16) as i16,
            ));
            r += 1;
        }
        for j in 0..8usize {
            let xb = xq.add(off + j * 32);
            let x0 = _mm256_loadu_si256(xb as *const __m256i);
            let x1 = _mm256_loadu_si256(xb.add(16) as *const __m256i);
            let sdot = _mm256_cvtepi32_ps(_mm256_add_epi32(
                _mm256_madd_epi16(ones, x0),
                _mm256_madd_epi16(ones, x1),
            ));
            let mut r = 0usize;
            while r < R {
                let q = p.add(r * row_bytes);
                let (sc, mm) = get_scale_min_k4(j, q.add(4));
                let dsc = _mm256_mul_ps(dvr[r], _mm256_set1_ps(sc as f32));
                let dmm = _mm256_mul_ps(dmvr[r], _mm256_set1_ps(mm as f32));
                let qb = _mm256_loadu_si256(q.add(16 + 32 * (j / 2)) as *const __m256i);
                let nib = if (j & 1) == 0 {
                    _mm256_and_si256(qb, m4)
                } else {
                    _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4)
                };
                let lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(nib));
                let hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(nib, 1));
                let idot = _mm256_add_epi32(_mm256_madd_epi16(lo, x0), _mm256_madd_epi16(hi, x1));
                acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(idot), dsc, acc[r]);
                acc[r] = _mm256_fnmadd_ps(sdot, dmm, acc[r]);
                r += 1;
            }
        }
        off += 256;
        p = p.add(144);
    }
    let mut r = 0usize;
    while r < R {
        let yp = y.add(r);
        let v = hsum_ps(acc[r]) * scale;
        *yp = if accumulate { *yp + v } else { v };
        r += 1;
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn ref_q4_0_rows_i16<const R: usize>(
    src: *const u8,
    row_bytes: usize,
    xq: *const i16,
    scale: f32,
    cols: usize,
    y: *mut f32,
    accumulate: bool,
) {
    let m4 = _mm_set1_epi8(0x0F);
    let v8 = _mm256_set1_epi16(8);
    let mut acc = [_mm256_setzero_ps(); R];
    let mut off = 0usize;
    let mut p = src;
    while off < cols {
        let x0 = _mm256_loadu_si256(xq.add(off) as *const __m256i);
        let x1 = _mm256_loadu_si256(xq.add(off + 16) as *const __m256i);
        let mut r = 0usize;
        while r < R {
            let q = p.add(r * row_bytes);
            let dv = _mm256_cvtph_ps(_mm_set1_epi16(
                std::ptr::read_unaligned(q as *const u16) as i16,
            ));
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
    let mut r = 0usize;
    while r < R {
        let yp = y.add(r);
        let v = hsum_ps(acc[r]) * scale;
        *yp = if accumulate { *yp + v } else { v };
        r += 1;
    }
}

unsafe fn ref_quant_rows_i16(
    t: DType,
    src: *const u8,
    xq: *const i16,
    scale: f32,
    n_rows: usize,
    cols: usize,
    y: *mut f32,
) {
    let block = t.type_block() as usize;
    let row_bytes = t.type_size() * (cols / block);
    let mut r = 0usize;
    while r < n_rows {
        let left = n_rows - r;
        let p = src.add(r * row_bytes);
        let yp = y.add(r);
        match t {
            DType::Q4K if left >= 8 => {
                ref_q4_k_rows_i16::<8>(p, row_bytes, xq, scale, cols, yp, false);
                r += 8;
            }
            DType::Q4K if left >= 4 => {
                ref_q4_k_rows_i16::<4>(p, row_bytes, xq, scale, cols, yp, false);
                r += 4;
            }
            DType::Q4_0 if left >= 8 => {
                ref_q4_0_rows_i16::<8>(p, row_bytes, xq, scale, cols, yp, false);
                r += 8;
            }
            DType::Q4_0 if left >= 4 => {
                ref_q4_0_rows_i16::<4>(p, row_bytes, xq, scale, cols, yp, false);
                r += 4;
            }
            _ => {
                simd::quant_rows_i16(t, p, xq, scale, 1, cols, yp, false);
                r += 1;
            }
        }
    }
}

fn main() {
    let path = std::env::args().nth(1).expect("model path");
    let max_rows: usize = std::env::args()
        .nth(2)
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let reps: usize = std::env::args()
        .nth(3)
        .and_then(|v| v.parse().ok())
        .unwrap_or(7);

    let g = Gguf::open(&path).expect("gguf");
    let mut best: Option<(u64, usize)> = None;
    for (i, t) in g.tensors.iter().enumerate() {
        let dt = DType::from_u32(t.type_).expect("dtype");
        if t.ndims == 2 && dt.is_quant() {
            let elems = t.n_elements;
            if best.map(|(e, _)| elems > e).unwrap_or(true) {
                best = Some((elems, i));
            }
        }
    }
    let (_, idx) = best.expect("no quantised 2-D tensor");
    let w = &g.tensors[idx];
    let wtype = DType::from_u32(w.type_).expect("dtype");
    let cols = w.dims[0] as usize;
    let rows = (w.dims[1] as usize).min(max_rows);
    let block = wtype.type_block() as usize;
    let row_bytes = wtype.type_size() * (cols / block);

    println!(
        "tensor={} type={} rows={} cols={} ({} MiB streamed per pass)",
        w.name,
        wtype.type_name(),
        rows,
        cols,
        (rows * row_bytes) / (1 << 20)
    );

    let x: Vec<f32> = (0..cols)
        .map(|i| ((i as f32 * 0.017).sin() * 0.5) + 0.1)
        .collect();
    let mut xq = vec![0i16; cols];
    let scale = unsafe { crate::ref_quantize_i16(x.as_ptr(), xq.as_mut_ptr(), cols) };
    let mut y_c = vec![0f32; rows];
    let mut y_r = vec![0f32; rows];

    unsafe {
        simd::quant_rows_i16(
            wtype,
            w.data,
            xq.as_ptr(),
            scale,
            rows,
            cols,
            y_c.as_mut_ptr(),
            false,
        );
        ref_quant_rows_i16(
            wtype,
            w.data,
            xq.as_ptr(),
            scale,
            rows,
            cols,
            y_r.as_mut_ptr(),
        );
    }
    let mut max_rel = 0.0f32;
    for i in 0..rows {
        let d = (y_c[i] - y_r[i]).abs();
        let s = y_r[i].abs().max(1e-6);
        max_rel = max_rel.max(d / s);
    }
    println!("output agreement: max relative difference {max_rel:.3e}");
    assert!(max_rel < 1e-6, "C and Rust kernels disagree: {max_rel}");

    let bytes = (rows * row_bytes) as f64;
    let macs = (rows * cols) as f64;
    let mut best_c = f64::INFINITY;
    let mut best_r = f64::INFINITY;
    for _ in 0..reps {
        let t0 = Instant::now();
        unsafe {
            simd::quant_rows_i16(
                wtype,
                w.data,
                xq.as_ptr(),
                scale,
                rows,
                cols,
                y_c.as_mut_ptr(),
                false,
            )
        };
        best_c = best_c.min(t0.elapsed().as_secs_f64());

        let t0 = Instant::now();
        unsafe {
            ref_quant_rows_i16(
                wtype,
                w.data,
                xq.as_ptr(),
                scale,
                rows,
                cols,
                y_r.as_mut_ptr(),
            )
        };
        best_r = best_r.min(t0.elapsed().as_secs_f64());
    }

    println!(
        "c99      {:.3} s  {:.2} GB/s  {:.2} GMAC/s",
        best_c,
        bytes / best_c / 1e9,
        macs / best_c / 1e9
    );
    println!(
        "rust ref {:.3} s  {:.2} GB/s  {:.2} GMAC/s",
        best_r,
        bytes / best_r / 1e9,
        macs / best_r / 1e9
    );
    println!("c99 / rust = {:.4}x", best_r / best_c);
}
