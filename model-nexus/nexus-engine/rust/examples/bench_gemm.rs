use nexus::core::dtype::DType;
use nexus::core::ops;
use nexus::core::tensor::{tensor_row_size, Tensor};
use nexus::platform::{time_now, Pool};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let threads: i32 = a.first().and_then(|s| s.parse().ok()).unwrap_or(4);
    let dt = a.get(1).map(|s| s.as_str()).unwrap_or("q4k");
    let rows: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(2338);
    let cols: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(2560);
    let native: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(cols);
    let nt_max: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(10);
    let reps: usize = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(3);

    let (dtype, padded) = match dt {
        "q4_0" => (DType::Q4_0, false),
        "q4_0pad" => (DType::Q4_0, true),
        _ => (DType::Q4K, false),
    };
    let mut w0 = Tensor::empty();
    w0.type_ = dtype;
    w0.ndims = 2;
    w0.dims[0] = cols as u64;
    w0.dims[1] = rows as u64;
    let row_bytes = tensor_row_size(&w0);
    let span = row_bytes * rows;
    let copies = reps.max(6);

    let mut bufs: Vec<Vec<u8>> = Vec::with_capacity(copies);
    let mut state = 0x1234_5678u64;
    for _ in 0..copies {
        let mut bytes = vec![0u8; span];
        for b in bytes.iter_mut() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (state >> 33) as u8;
        }
        if dtype == DType::Q4_0 {
            for r in 0..rows {
                for c in 0..cols / 32 {
                    let p = r * row_bytes + c * 18;
                    bytes[p] = 0x00;
                    bytes[p + 1] = 0x3C;
                }
            }
        } else {
            for r in 0..rows {
                for c in 0..cols / 256 {
                    let p = r * row_bytes + c * 144;
                    bytes[p] = 0x00;
                    bytes[p + 1] = 0x3C;
                    bytes[p + 2] = 0x00;
                    bytes[p + 3] = 0x3C;
                }
            }
        }
        bufs.push(bytes);
    }

    let pool = Pool::create(threads).ok();
    let nt_w = nt_max.max(1);
    let mut x = vec![0.0f32; nt_w * cols];
    for (i, v) in x.iter_mut().enumerate() {
        *v = (((i * 37) % 101) as f32 / 101.0 - 0.5) * 2.0;
    }
    let mut y = vec![0.0f32; nt_w * rows];

    for _ in 0..3 {
        for rep in 0..copies {
            let mut w = w0;
            w.data = bufs[rep].as_ptr();
            y[..rows].iter_mut().for_each(|v| *v = 0.0);
            unsafe {
                if padded {
                    ops::matmul_padded(&w, x.as_ptr(), native, 1, y.as_mut_ptr(), &pool);
                } else {
                    ops::matmul(&w, x.as_ptr(), 1, y.as_mut_ptr(), &pool);
                }
            }
        }
    }

    println!(
        "dtype={} rows={} cols={} native={} threads={} weight_mib={:.1}",
        dt,
        rows,
        cols,
        native,
        threads,
        span as f64 / (1024.0 * 1024.0)
    );

    let mut best_of: Vec<f64> = vec![f64::MAX; nt_w + 1];
    let mut med_of: Vec<f64> = vec![0.0; nt_w + 1];
    for nt in 1..=nt_max {
        let mut times = Vec::with_capacity(reps);
        for rep in 0..reps {
            let mut w = w0;
            w.data = bufs[(rep + nt) % copies].as_ptr();
            y[..nt * rows].iter_mut().for_each(|v| *v = 0.0);
            let t0 = time_now();
            unsafe {
                if padded {
                    ops::matmul_padded(&w, x.as_ptr(), native, nt, y.as_mut_ptr(), &pool);
                } else {
                    ops::matmul(&w, x.as_ptr(), nt, y.as_mut_ptr(), &pool);
                }
            }
            times.push(time_now() - t0);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        best_of[nt] = times[0];
        med_of[nt] = times[times.len() / 2];
    }
    let t1 = best_of[1];
    let med1 = med_of[1];
    for nt in 1..=nt_max {
        let macs = (rows * cols * nt) as f64;
        let cost = med_of[nt] / med1;
        println!(
            "nt={:<3} best={:.4}s med={:.4}s  {:6.1} GMAC/s  {:5.2} GB/s(w)  cost={:.2}x  per_token={:.2}x",
            nt,
            best_of[nt],
            med_of[nt],
            macs / med_of[nt] / 1e9,
            span as f64 / med_of[nt] / 1e9,
            cost,
            cost / nt as f64
        );
    }
}
