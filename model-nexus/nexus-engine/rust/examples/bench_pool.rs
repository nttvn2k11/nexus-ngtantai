use nexus::platform::{time_now, Pool};

unsafe fn noop(_arg: *const u8, _tid: usize, _nt: usize) {}

fn main() {
    let threads: i32 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let iters = 2000;
    let pool = Pool::create(threads).unwrap();
    for _ in 0..200 {
        unsafe { pool.parallel(noop, std::ptr::null()) };
    }
    let t0 = time_now();
    for _ in 0..iters {
        unsafe { pool.parallel(noop, std::ptr::null()) };
    }
    let dt = time_now() - t0;
    println!(
        "threads={} dispatch_us={:.2} total_us={:.1}",
        threads,
        dt * 1e6 / iters as f64,
        dt * 1e6
    );
}
