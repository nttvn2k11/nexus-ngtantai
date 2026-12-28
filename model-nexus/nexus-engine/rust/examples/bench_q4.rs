use nexus::core::dtype::DType;
use nexus::core::simd::{has_quant_kernel, quant_row_dot};
use std::time::Instant;

fn main() {
    if !has_quant_kernel(DType::Q4_0) {
        println!("no AVX2 Q4_0 kernel");
        return;
    }
    let cols = 2560usize;
    let rows = 2338usize;
    let reps = 40usize;
    let row_bytes = cols / 32 * 18;
    let mut w = vec![0u8; row_bytes * rows];
    let mut state = 0x12345678u64;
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
    let mut y = vec![0.0f32; rows];
    let run = |y: &mut Vec<f32>| {
        for r in 0..rows {
            unsafe {
                y[r] = quant_row_dot(DType::Q4_0, w.as_ptr().add(r * row_bytes), x.as_ptr(), cols)
            };
        }
    };
    run(&mut y);
    let mut total = 0.0f64;
    for _ in 0..reps {
        let t = Instant::now();
        run(&mut y);
        total += t.elapsed().as_secs_f64();
    }
    let weights = (rows * cols * reps) as f64;
    let bytes = (row_bytes * rows * reps) as f64;
    println!(
        "q4_dot: {:.3} Gweights/s, {:.3} GB/s, {:.3} s total, checksum={:.4}",
        weights / total / 1e9,
        bytes / total / 1e9,
        total,
        y[rows - 1]
    );
}
