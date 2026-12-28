use nexus::model::engine::{Engine, EngineConfig};
use nexus::model::model;
use nexus::model::tokenizer::Tokenizer;

fn main() {
    let path = std::env::args().nth(1).expect("model path");
    let max_tokens: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let m = model::load(&path).expect("load");
    let vocab = m.vocab as usize;
    let tok = Tokenizer::from_gguf(&m.gguf).expect("tokenizer");
    let ids = tok.encode("Th\u{1ee7} \u{0111}\u{00f4} c\u{1ee7}a Vi\u{1ec7}t Nam l\u{00e0} H\u{00e0} N\u{1ed9}i.".as_bytes(), true);
    drop(m);
    let mut logits = vec![0.0f32; vocab];
    let mut prev: Option<Vec<f32>> = None;
    for n in 1..=max_tokens.min(ids.len()) {
        let m2 = model::load(&path).expect("load2");
        let cfg = EngineConfig {
            context: 64,
            threads: 4,
            max_batch: 16,
            ..Default::default()
        };
        let mut e = Engine::create(m2, &cfg).expect("engine");
        e.eval(&ids[..n], 0, &mut logits).expect("eval");
        let best = (0..vocab)
            .max_by(|&a, &b| logits[a].partial_cmp(&logits[b]).unwrap())
            .unwrap();
        let top = logits[best];
        let drift = match &prev {
            Some(p) => p
                .iter()
                .zip(logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max),
            None => 0.0,
        };
        println!("n={} greedy={} logit={:.4} max_drift_vs_prev_n={:.5}", n, best, top, drift);
        prev = Some(logits.clone());
        drop(e);
    }
}