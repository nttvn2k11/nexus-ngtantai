use nexus::model::engine::{Engine, EngineConfig};
use nexus::model::model;
use nexus::model::sampler::sampler_defaults;
use nexus::model::tokenizer::Tokenizer;

fn run(path: &str, name: &str, cfg: EngineConfig, ids: &[i32], n: i32) {
    let m = model::load(path).expect("load");
    let mut e = Engine::create(m, &cfg).expect("engine");
    let mut sp = sampler_defaults();
    sp.temperature = 0.0;
    sp.repetition_penalty = 1.0;
    let mut out = vec![0i32; n as usize];
    let got = e.generate(ids, n, &sp, &mut out, None).unwrap_or(0);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in &out[..got] {
        h ^= t as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    println!(
        "{:<18} n={:<3} digest={:016x} first={:?}",
        name,
        got,
        h,
        &out[..got.min(6)]
    );
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let path = &a[0];
    let n: i32 = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(16);
    let m = model::load(path).expect("load");
    let tok = Tokenizer::from_gguf(&m.gguf).expect("tokenizer");
    let ids = tok.encode(
        "Explain in one paragraph why rivers bend: ".as_bytes(),
        true,
    );
    drop(m);
    let base = || EngineConfig {
        context: 512,
        threads: 4,
        max_batch: 32,
        lookahead: 0,
        ..Default::default()
    };
    run(path, "plain", base(), &ids, n);
    run(path, "window=8", EngineConfig { window: 8, ..base() }, &ids, n);
    run(path, "window=32", EngineConfig { window: 32, ..base() }, &ids, n);
    run(path, "recency=0.1", EngineConfig { recency_rate: 0.1, ..base() }, &ids, n);
    run(path, "kv_i8", EngineConfig { kv_i8: true, ..base() }, &ids, n);
    run(path, "kv_f32", EngineConfig { kv_f32: true, ..base() }, &ids, n);
    run(
        path,
        "lookahead=2",
        EngineConfig { lookahead: 2, max_candidates: 4, ..base() },
        &ids,
        n
    );
    run(
        path,
        "window+la",
        EngineConfig { window: 16, lookahead: 2, max_candidates: 4, ..base() },
        &ids,
        n
    );
}