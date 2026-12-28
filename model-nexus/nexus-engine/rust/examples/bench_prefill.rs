use nexus::core::dtype::DType;
use nexus::core::quant::row_dot_multi;
use std::time::Instant;

fn main() {
    let cols = 2560usize;
    let rows = 2338usize;
    let nt = 8usize;
    let row_bytes = cols / 32 * 18;
    let mut w = vec![0u8; row_bytes * rows];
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
    let x: Vec<f32> = (0..nt * cols)
        .map(|i| (i % 17) as f32 / 17.0 - 0.5)
        .collect();
    let mut y = vec![0.0f32; nt * rows];
    let reps = 10;
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        for r in 0..rows {
            unsafe {
                row_dot_multi(
                    DType::Q4_0,
                    w.as_ptr().add(r * row_bytes),
                    x.as_ptr(),
                    nt,
                    cols,
                    y.as_mut_ptr().add(r),
                    rows,
                );
            }
        }
        let dt = t.elapsed().as_secs_f64();
        if dt < best {
            best = dt;
        }
    }
    let macs = (rows * cols * nt) as f64 * reps as f64 / reps as f64;
    println!(
        "prefill row_dot n_tokens={} : {:.3} s/iter, {:.2} GMAC/s",
        nt,
        best,
        macs / best / 1e9
    );
}
