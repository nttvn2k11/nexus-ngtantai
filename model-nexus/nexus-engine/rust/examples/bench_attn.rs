use nexus::core::kernels;
use nexus::core::simd;
use nexus::platform::{time_now, Pool};

#[derive(Clone, Copy)]
struct Args {
    k: *const u16,
    v: *const u16,
    q: *const f32,
    out: *mut f32,
    kv_dim: usize,
    dim: usize,
    group: usize,
    keys: usize,
    tq: usize,
    fused: bool,
}

unsafe fn worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const Args);
    let per = (a.keys + nthreads - 1) / nthreads;
    let lo = tid * per;
    let hi = a.keys.min(lo + per);
    let ob = a.out.add(tid * a.tq * a.group * a.dim);
    let mut sc = [0.0f32; 64];
    for s in lo..hi {
        let kp = a.k.add(s * a.kv_dim);
        let vp = a.v.add(s * a.kv_dim);
        for qt in 0..a.tq {
            let qp = a.q.add(qt * a.group * a.dim);
            let op = ob.add(qt * a.group * a.dim);
            if a.fused {
                simd::dot_f16_group::<5>(kp, qp, a.dim, sc.as_mut_ptr().add(qt * a.group));
                for gh in 0..a.group {
                    sc[qt * a.group + gh] *= 0.088;
                }
                simd::axpy_f16_group::<5>(vp, sc.as_ptr().add(qt * a.group), op, a.dim);
            } else {
                for gh in 0..a.group {
                    sc[qt * a.group + gh] = kernels::dot_f16(kp, qp.add(gh * a.dim), a.dim) * 0.088;
                }
                for gh in 0..a.group {
                    kernels::axpy_f16(op.add(gh * a.dim), vp, sc[qt * a.group + gh], a.dim);
                }
            }
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let group: usize = a.first().and_then(|s| s.parse().ok()).unwrap_or(5);
    let dim: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(128);
    let keys: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(2048);
    let reps: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(5);
    let threads: i32 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
    let tq: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
    let fused = a.get(6).map(|s| s == "fused").unwrap_or(false);

    let kv_dim = 4 * dim;
    let mut k = vec![0u16; keys * kv_dim];
    let mut v = vec![0u16; keys * kv_dim];
    let mut state = 0x2468_ace0u64;
    let mut rnd = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let x = ((state >> 33) as f32 / 4294967296.0) * 2.0 - 1.0;
        half(x)
    };
    for s in 0..keys {
        for d in 0..kv_dim {
            k[s * kv_dim + d] = rnd();
            v[s * kv_dim + d] = rnd();
        }
    }

    let mut q = vec![0.0f32; tq * group * dim];
    for (i, x) in q.iter_mut().enumerate() {
        *x = (((i * 37) % 101) as f32 / 101.0 - 0.5) * 0.5;
    }

    let pool = Pool::create(threads).ok();
    let nthreads = threads.max(1) as usize;
    let mut out = vec![0.0f32; tq * group * dim * nthreads];
    let args = Args {
        k: k.as_ptr(),
        v: v.as_ptr(),
        q: q.as_ptr(),
        out: out.as_mut_ptr(),
        kv_dim,
        dim,
        group,
        keys,
        tq,
        fused,
    };
    let macs = (keys * tq * group * dim * 2) as f64;
    let bytes = (keys * kv_dim * 2 * 2) as f64;
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t0 = time_now();
        match &pool {
            Some(p) if p.threads() > 1 => unsafe {
                p.parallel(worker, &args as *const Args as *const u8)
            },
            _ => unsafe { worker(&args as *const Args as *const u8, 0, 1) },
        }
        let dt = time_now() - t0;
        if dt < best {
            best = dt;
        }
    }
    println!(
        "group={} dim={} keys={} tq={} fused={} threads={} best={:.4}s -> {:.1} GMAC/s, {:.1} GB/s kv, {:.1} ns/key/thread, out0={:.4}",
        group,
        dim,
        keys,
        tq,
        fused,
        nthreads,
        best,
        macs / best / 1e9,
        bytes / best / 1e9,
        best / keys as f64 * 1e9 / nthreads as f64,
        out[0]
    );
}

fn half(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let man = ((bits >> 13) & 0x3FF) as u16;
    sign | ((exp.max(0) as u16) << 10) | man
}