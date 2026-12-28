use nexus::core::dtype::DType;
use nexus::core::ops;
use nexus::core::quant;
use nexus::core::tensor::{Tensor, tensor_row_size};
use nexus::platform::Pool;

fn main() {
    let cols: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(64);
    let rows: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(6);
    let nt: usize = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(5);
    let threads: i32 = std::env::args().nth(4).and_then(|s| s.parse().ok()).unwrap_or(4);

    let mut w = Tensor::empty();
    w.type_ = DType::Q4_0;
    w.ndims = 2;
    w.dims[0] = cols as u64;
    w.dims[1] = rows as u64;
    let row_bytes = tensor_row_size(&w);
    let mut bytes = vec![0u8; row_bytes * rows];
    let mut state = 0x1234_5678u64;
    for b in bytes.iter_mut() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        *b = (state >> 33) as u8;
    }
    for r in 0..rows {
        for c in 0..cols / 32 {
            let p = r * row_bytes + c * 18;
            bytes[p] = 0x00;
            bytes[p + 1] = 0x3C;
        }
    }
    w.data = bytes.as_ptr();

    let mut x = vec![0.0f32; nt * cols];
    for (i, v) in x.iter_mut().enumerate() {
        *v = (((i * 37) % 101) as f32 / 101.0 - 0.5) * 2.0;
    }
    let mut y_ref = vec![0.0f32; nt * rows];
    let mut y_act = vec![0.0f32; nt * rows];

    unsafe {
        for r in 0..rows {
            quant::row_dot_multi(
                DType::Q4_0,
                w.data.add(r * row_bytes),
                x.as_ptr(),
                nt,
                cols,
                y_ref.as_mut_ptr().add(r),
                rows,
            );
        }
        match Pool::create(threads) {
            Ok(p) => ops::matmul(&w, x.as_ptr(), nt, y_act.as_mut_ptr(), &Some(p)),
            Err(_) => ops::matmul(&w, x.as_ptr(), nt, y_act.as_mut_ptr(), &None),
        }
    }

    let mut worst = 0.0f32;
    let mut worst_at = (0usize, 0usize);
    for t in 0..nt {
        for r in 0..rows {
            let a = y_ref[t * rows + r];
            let b = y_act[t * rows + r];
            let denom = a.abs().max(1.0);
            let e = (a - b).abs() / denom;
            if e > worst {
                worst = e;
                worst_at = (t, r);
            }
        }
    }
    println!(
        "cols={} rows={} tokens={} threads={} max_rel_err={:.3e} at token {} row {}",
        cols, rows, nt, threads, worst, worst_at.0, worst_at.1
    );
    for t in 0..nt.min(3) {
        let a: Vec<String> = (0..rows.min(4))
            .map(|r| format!("{:.4}", y_ref[t * rows + r]))
            .collect();
        let b: Vec<String> = (0..rows.min(4))
            .map(|r| format!("{:.4}", y_act[t * rows + r]))
            .collect();
        println!("  t{} ref=[{}] got=[{}]", t, a.join(" "), b.join(" "));
    }
}