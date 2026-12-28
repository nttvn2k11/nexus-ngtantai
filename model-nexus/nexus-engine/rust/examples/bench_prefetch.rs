use nexus::core::dtype::DType;
use nexus::core::simd::quant_row_dot;
use nexus::platform::{time_now, Pool};
use std::arch::x86_64::_mm_prefetch;

#[derive(Clone, Copy)]
struct Args {
    data: *const u8,
    row_bytes: usize,
    cols: usize,
    rows: usize,
    x: *const f32,
    y: *mut f32,
    dist: usize,
    nta: bool,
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
        if a.dist > 0 {
            let ahead = r + a.dist;
            if ahead < a.rows {
                let p = a.data.add(ahead * a.row_bytes) as *const i8;
                if a.nta {
                    _mm_prefetch(p, 3);
                } else {
                    _mm_prefetch(p, 0);
                }
            }
        }
        *a.y.add(r) = quant_row_dot(DType::Q4_0, a.data.add(r * a.row_bytes), a.x, a.cols);
    }
}

fn run(pool: &Pool, base: &Args, dist: usize, nta: bool) -> f64 {
    let args = Args { dist, nta, ..*base };
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t = time_now();
        unsafe { pool.parallel(worker, &args as *const Args as *const u8) };
        let dt = time_now() - t;
        if dt < best {
            best = dt;
        }
    }
    best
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

    let base = Args {
        data: w.as_ptr(),
        row_bytes,
        cols,
        rows,
        x: x.as_ptr(),
        y: y.as_mut_ptr(),
        dist: 0,
        nta: false,
    };
    let pool = Pool::create(threads).unwrap();
    let bytes = (rows * row_bytes) as f64;

    let strategies: &[(usize, bool, &str)] = &[
        (0, false, "none"),
        (3, false, "T0 d3"),
        (8, false, "T0 d8"),
        (16, false, "T0 d16"),
        (3, true, "NTA d3"),
        (8, true, "NTA d8"),
        (16, true, "NTA d16"),
    ];
    println!("gemv threads={} matrix={:.0} MiB", threads, bytes / (1024.0 * 1024.0));
    let mut best_gbs = 0.0f64;
    let mut best_name = "";
    for &(dist, nta, name) in strategies {
        let dt = run(&pool, &base, dist, nta);
        let gbs = bytes / dt / 1e9;
        println!("  {:<8} best={:.4}s -> {:.2} GB/s", name, dt, gbs);
        if gbs > best_gbs {
            best_gbs = gbs;
            best_name = name;
        }
    }
    println!("winner: {} ({:.2} GB/s)", best_name, best_gbs);
}