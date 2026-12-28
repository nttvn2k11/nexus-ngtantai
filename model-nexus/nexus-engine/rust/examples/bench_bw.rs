use nexus::platform::{time_now, Pool};
use std::arch::x86_64::{_mm256_add_epi64, _mm256_loadu_si256, _mm256_setzero_si256};

struct Args {
    data: *const u8,
    bytes: usize,
    out: *mut u64,
}

#[target_feature(enable = "avx2")]
unsafe fn read_sum(data: *const u8, bytes: usize) -> u64 {
    let mut acc = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 32 <= bytes {
        let v = _mm256_loadu_si256(data.add(i) as *const _);
        acc = _mm256_add_epi64(acc, v);
        i += 32;
    }
    let mut buf = [0u64; 4];
    std::ptr::write_unaligned(buf.as_mut_ptr() as *mut _, acc);
    buf[0] ^ buf[1] ^ buf[2] ^ buf[3]
}

unsafe fn worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const Args);
    let chunk = a.bytes / nthreads;
    let start = tid * chunk;
    let end = if tid + 1 == nthreads { a.bytes } else { start + chunk };
    *a.out.add(tid) = read_sum(a.data.add(start), end - start);
}

fn main() {
    let threads: i32 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(8);
    let mib: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(256);
    let bytes = mib * 1024 * 1024;
    let mut data = vec![0u8; bytes];
    let mut state = 0x1234_5678u64;
    for b in data.iter_mut() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        *b = (state >> 33) as u8;
    }
    let mut out = vec![0u64; threads.max(1) as usize];
    let args = Args { data: data.as_ptr(), bytes, out: out.as_mut_ptr() };
    let pool = Pool::create(threads).unwrap();
    let mut best = f64::MAX;
    for _ in 0..6 {
        let t = time_now();
        unsafe { pool.parallel(worker, &args as *const Args as *const u8) };
        let dt = time_now() - t;
        if dt < best {
            best = dt;
        }
    }
    let sink: u64 = out.iter().fold(0, |a, b| a ^ b);
    println!(
        "bw threads={} buffer={} MiB best={:.4}s -> {:.2} GB/s (sink={})",
        threads,
        mib,
        best,
        bytes as f64 / best / 1e9,
        sink
    );
}
