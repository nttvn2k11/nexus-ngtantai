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
    tile: usize,
    spread: bool,
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4_0_rows_i16<const R: usize>(
    src: *const u8,
    row_bytes: usize,
    xq: *const i16,
    scale: f32,
    cols: usize,
    y: *mut f32,
) {
    use std::arch::x86_64::*;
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
    let mut r = 0usize;
    while r < R {
        *y.add(r) = hsum(acc[r]) * scale;
        r += 1;
    }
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

unsafe fn run_rows(a: &Args, base: *const u8, start: usize, n: usize, y: *mut f32) {
    match a.tile {
        1 => {
            for r in start..start + n {
                simd::quant_row_dot_multi_i16(
                    DType::Q4_0,
                    base.add(r * a.row_bytes),
                    a.xq,
                    a.sx,
                    1,
                    a.cols,
                    y.add(r - start),
                    1,
                    false,
                );
            }
        }
        4 => {
            let mut r = start;
            while r + 4 <= start + n {
                q4_0_rows_i16::<4>(base.add(r * a.row_bytes), a.row_bytes, a.xq, *a.sx, a.cols, y.add(r - start));
                r += 4;
            }
        }
        _ => {
            let mut r = start;
            while r + 8 <= start + n {
                q4_0_rows_i16::<8>(base.add(r * a.row_bytes), a.row_bytes, a.xq, *a.sx, a.cols, y.add(r - start));
                r += 8;
            }
        }
    }
}

unsafe fn worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const Args);
    if a.spread {
        let n = a.rows & !7;
        run_rows(a, a.data.add(tid * n * a.row_bytes), 0, n, a.y.add(tid * n));
    } else {
        let chunk = (a.rows / nthreads) & !7;
        let start = tid * chunk;
        let n = if tid + 1 == nthreads { a.rows - start } else { chunk };
        run_rows(a, a.data, start, n, a.y.add(start));
    }
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: bench_mmap_rows <file> [threads] [offset_mib] [mib] [one|spread]");
    let threads: i32 = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let off_mib: usize = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(0);
    let mib: usize = std::env::args().nth(4).and_then(|s| s.parse().ok()).unwrap_or(3);
    let spread = std::env::args().nth(5).map(|s| s == "spread").unwrap_or(false);
    let file = std::fs::File::open(&path).expect("open");
    let map = unsafe { memmap2::Mmap::map(&file) }.expect("mmap");
    let _ = map.advise(memmap2::Advice::HugePage);

    let cols = 2560usize;
    let row_bytes = cols / 32 * 18;
    let tensors = if spread { threads as usize } else { 1 };
    let total_mib = mib * tensors;
    let region = off_mib * 1024 * 1024;
    let mut rows = (mib * 1024 * 1024) / row_bytes;
    rows &= !7;
    assert!(
        region + tensors * rows * row_bytes <= map.len(),
        "window past end of file"
    );

    let mut x = vec![0.0f32; cols];
    for (i, v) in x.iter_mut().enumerate() {
        *v = (i % 17) as f32 / 17.0 - 0.5;
    }
    let mut xq = vec![0i16; cols];
    let sx = unsafe { nexus::core::kernels::quantize_i16(x.as_ptr(), xq.as_mut_ptr(), cols) };
    let mut y = vec![0.0f32; tensors * rows];
    let base = Args {
        data: unsafe { map.as_ptr().add(region) },
        row_bytes,
        cols,
        rows,
        xq: xq.as_ptr(),
        sx: &sx as *const f32,
        y: y.as_mut_ptr(),
        tile: 1,
        spread,
    };
    let pool = Pool::create(threads).unwrap();
    let bytes = (tensors * rows * row_bytes) as f64;
    println!(
        "window={} MiB x {} tensor(s) mode={} rows/tensor={} threads={}",
        mib, tensors, if spread { "spread" } else { "one" }, rows, threads, 
    );
    for tile in [1usize, 4, 8] {
        let args = Args { tile, ..base };
        let mut best = f64::MAX;
        for _ in 0..6 {
            let t = time_now();
            unsafe { pool.parallel(worker, &args as *const Args as *const u8) };
            let dt = time_now() - t;
            if dt < best {
                best = dt;
            }
        }
        println!("  tile={} best={:.4}s -> {:.2} GB/s", tile, best, bytes / best / 1e9);
    }
    let _ = total_mib;
    let _ = map.len();
}
