use nexus::model::engine::{Engine, EngineConfig};
use nexus::model::model;
use nexus::model::tokenizer::Tokenizer;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let path = &a[0];
    let ctx: i32 = a[1].parse().unwrap();
    let threads: i32 = a[2].parse().unwrap();
    let max_batch: i32 = a[3].parse().unwrap();
    let n: usize = a[4].parse().unwrap();
    let m = model::load(path).expect("load");
    let vocab = m.vocab as usize;
    let tok = Tokenizer::from_gguf(&m.gguf).expect("tokenizer");
    let ids = tok.encode("Thủ đô của Việt Nam là Hà Nội.".as_bytes(), true);
    drop(m);
    let m2 = model::load(path).expect("load2");
    let cfg = EngineConfig {
        context: ctx,
        threads,
        max_batch,
        ..Default::default()
    };
    let mut e = Engine::create(m2, &cfg).expect("engine");
    let mut logits = vec![0.0f32; vocab];
    let take = n.min(ids.len());
    e.eval(&ids[..take], 0, &mut logits).expect("eval");
    let best = (0..vocab)
        .max_by(|&x, &y| logits[x].partial_cmp(&logits[y]).unwrap())
        .unwrap();
    let sum: f32 = logits.iter().sum();
    println!(
        "ctx={} threads={} batch={} n={} greedy={} logit={:.4} sum={:.4}",
        e.context(),
        e.threads(),
        max_batch,
        take,
        best,
        logits[best],
        sum
    );
}