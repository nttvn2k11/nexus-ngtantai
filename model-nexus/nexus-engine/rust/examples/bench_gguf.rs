use nexus::gguf::gguf::Gguf;
use std::time::Instant;

fn main() {
    let path = match std::env::args().nth(1) {
        Some(p) => p,
        None => {
            eprintln!("usage: bench_gguf <model.gguf>");
            return;
        }
    };
    let reps = 20;
    let t = Instant::now();
    let mut n = 0u64;
    for _ in 0..reps {
        n = Gguf::open(&path).expect("open").n_tensors;
    }
    println!(
        "gguf open: {:.3} ms/iter (tensors={})",
        t.elapsed().as_secs_f64() * 1e3 / reps as f64,
        n
    );
}
