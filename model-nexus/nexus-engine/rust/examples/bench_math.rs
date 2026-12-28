use nexus::core::simd;
use std::time::Instant;

fn main() {
    let n = 9352usize;
    let reps = 2000;
    let mut g = vec![0.5f32; n];
    let u = vec![0.7f32; n];
    let t = Instant::now();
    for _ in 0..reps {
        unsafe { simd::swiglu(g.as_mut_ptr(), u.as_ptr(), n) };
    }
    println!(
        "swiglu: {:.1} ns per {}-elem call",
        t.elapsed().as_secs_f64() * 1e9 / reps as f64,
        n
    );

    let m = 2048usize;
    let mut s = vec![0.01f32; m];
    let t = Instant::now();
    for _ in 0..reps {
        unsafe { simd::softmax(s.as_mut_ptr(), m) };
    }
    println!(
        "softmax: {:.1} ns per {}-elem call",
        t.elapsed().as_secs_f64() * 1e9 / reps as f64,
        m
    );
}
