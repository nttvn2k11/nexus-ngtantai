use nexus::core::dtype::DType;
use nexus::core::simd::quant_row_dot;
use nexus::platform::{time_now, Pool};

struct Args {
    data: *const u8,
    row_bytes: usize,
    cols: usize,
    rows: usize,
    x: *const f32,
    y: *mut f32,
}

unsafe fn worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const Args);
    let chunk = a.rows / nthreads;
    let start = tid * chunk;
    let end = if tid + 1 == nthreads {
        a.rows
    } else {
        start + chunk
    };
    for r in start..end {
        *a.y.add(r) = quant_row_dot(DType::Q4_0, a.data.add(r * a.row_bytes), a.x, a.cols);
    }
}

fn main() {
    let threads: i32 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let mib: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let cols = 2560usize;
    let row_bytes = cols / 32 * 18;
    let rows = (mib * 1024 * 1024) / row_bytes;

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
    let mut y = vec![0.0f32; rows];

    let args = Args {
        data: w.as_ptr(),
        row_bytes,
        cols,
        rows,
        x: x.as_ptr(),
        y: y.as_mut_ptr(),
    };
    let pool = Pool::create(threads).unwrap();
    let mut best = f64::MAX;
    for _ in 0..4 {
        let t = time_now();
        unsafe { pool.parallel(worker, &args as *const Args as *const u8) };
        let dt = time_now() - t;
        if dt < best {
            best = dt;
        }
    }
    let bytes = (rows * row_bytes) as f64;
    println!(
        "gemv threads={} matrix={:.0} MiB rows={} best={:.3}s -> {:.2} GB/s, {:.2} GMAC/s",
        threads,
        bytes / (1024.0 * 1024.0),
        rows,
        best,
        bytes / best / 1e9,
        (rows * cols) as f64 / best / 1e9
    );
}
