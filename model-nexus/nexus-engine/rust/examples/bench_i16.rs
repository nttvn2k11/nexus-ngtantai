use nexus::core::dtype::DType;
use nexus::core::simd;

fn quantize_row_q4_0(x: &[f32], out: &mut [u8]) {
    let nblocks = x.len() / 32;
    for b in 0..nblocks {
        let mut maxv = 0.0f32;
        for i in 0..32 {
            maxv = maxv.max(x[b * 32 + i].abs());
        }
        let d = maxv / 7.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let half = nexus::core::quant::f32_to_f16(d);
        out[b * 18] = (half & 0xFF) as u8;
        out[b * 18 + 1] = (half >> 8) as u8;
        for i in 0..16 {
            let q0 = ((x[b * 32 + i] * id).round().clamp(-8.0, 7.0) + 8.0) as u8;
            let q1 = ((x[b * 32 + 16 + i] * id).round().clamp(-8.0, 7.0) + 8.0) as u8;
            out[b * 18 + 2 + i] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
    }
}

fn main() {
    let rows = 2560usize;
    let cols = 2338usize;
    let nblocks = cols / 32;
    let row_bytes = nblocks * 18;

    let mut weights = vec![0u8; rows * row_bytes];
    let mut x = vec![0.0f32; cols];
    for i in 0..cols {
        x[i] = (i as f32 * 0.0731).sin() - 0.3;
    }
    let mut row = vec![0.0f32; cols];
    for r in 0..rows {
        for i in 0..cols {
            row[i] = ((r * 31 + i) as f32 * 0.0173).cos();
        }
        quantize_row_q4_0(&row, &mut weights[r * row_bytes..(r + 1) * row_bytes]);
    }

    let mut xq = vec![0i16; cols];
    let sx = unsafe { nexus::core::kernels::quantize_i16(x.as_ptr(), xq.as_mut_ptr(), cols) };

    let iters = 20;
    let mut y = vec![0.0f32; rows];
    let mut total = 0.0f32;

    for r in 0..rows {
        unsafe {
            simd::quant_row_dot_multi_i16(
                DType::Q4_0,
                weights.as_ptr().add(r * row_bytes),
                xq.as_ptr(),
                &sx,
                1,
                cols,
                y.as_mut_ptr().add(r),
                rows,
                false,
            );
        }
        total += y[r];
    }

    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        for r in 0..rows {
            unsafe {
                simd::quant_row_dot_multi_i16(
                    DType::Q4_0,
                    weights.as_ptr().add(r * row_bytes),
                    xq.as_ptr(),
                    &sx,
                    1,
                    cols,
                    y.as_mut_ptr().add(r),
                    rows,
                    false,
                );
            }
        }
    }
    let el = t0.elapsed().as_secs_f64() / iters as f64;
    let bytes = rows * row_bytes;
    println!(
        "q4_0 i16 GEMV 1 thread: rows={} cols={} {:.3} ms/iter, {:.2} GB/s, checksum={}",
        rows,
        cols,
        el * 1e3,
        bytes as f64 / el / 1e9,
        total
    );

    let nthreads = 8usize;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        let waddr = weights.as_ptr() as usize;
        let yaddr = y.as_mut_ptr() as usize;
        let xqaddr = xq.as_ptr() as usize;
        let sxaddr = &sx as *const f32 as usize;
        std::thread::scope(|s| {
            let chunk = (rows + nthreads - 1) / nthreads;
            for tid in 0..nthreads {
                let start = tid * chunk;
                let end = usize::min(rows, start + chunk);
                s.spawn(move || {
                    for r in start..end {
                        unsafe {
                            simd::quant_row_dot_multi_i16(
                                DType::Q4_0,
                                (waddr as *const u8).add(r * row_bytes),
                                xqaddr as *const i16,
                                sxaddr as *const f32,
                                1,
                                cols,
                                (yaddr as *mut f32).add(r),
                                rows,
                                false,
                            );
                        }
                    }
                });
            }
        });
    }
    let el = t0.elapsed().as_secs_f64() / iters as f64;
    println!(
        "q4_0 i16 GEMV {} threads: {:.3} ms/iter, {:.2} GB/s aggregate",
        nthreads,
        el * 1e3,
        bytes as f64 / el / 1e9
    );
}