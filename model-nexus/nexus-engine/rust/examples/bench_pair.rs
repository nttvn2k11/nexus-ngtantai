use nexus::model::engine::{Engine, EngineConfig};
use nexus::model::model;
use nexus::model::sampler::sampler_defaults;
use nexus::model::tokenizer::Tokenizer;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let path = &a[0];
    let max_new: i32 = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(24);
    let ctx: i32 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let threads: i32 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    let m = model::load(path).expect("load");
    let tok = Tokenizer::from_gguf(&m.gguf).expect("tokenizer");
    let pa = tok.encode(b"Explain what a river delta is, briefly: ", true);
    let pb = tok.encode(b"Name three uses of copper and say why: ", true);
    let mut e = Engine::create(
        m,
        &EngineConfig {
            context: ctx,
            threads,
            max_batch: 32,
            lookahead: 0,
            lanes: 2,
            ..Default::default()
        },
    )
    .expect("engine");
    let mut sp = sampler_defaults();
    sp.temperature = 0.0;
    sp.repetition_penalty = 1.0;
    let n = max_new as usize;

    {
        let mut w = vec![0i32; 4];
        let _ = e.generate(&pa, 4, &sp, &mut w, None);
    }

    let mut pa_out = vec![0i32; n];
    let mut pb_out = vec![0i32; n];
    let t0 = Instant::now();
    let (na, nb) = e
        .generate_pair(&pa, &pb, max_new, max_new, &sp, &sp, &mut pa_out, &mut pb_out, None, None)
        .expect("pair");
    let pair_s = t0.elapsed().as_secs_f64();

    let mut sa_out = vec![0i32; n];
    let mut sb_out = vec![0i32; n];
    let t1 = Instant::now();
    let sa = e.generate(&pa, max_new, &sp, &mut sa_out, None).expect("a");
    let sb = e.generate(&pb, max_new, &sp, &mut sb_out, None).expect("b");
    let serial_s = t1.elapsed().as_secs_f64();

    println!(
        "pair   {} + {} tokens in {:.2}s = {:.2} tok/s",
        na,
        nb,
        pair_s,
        (na + nb) as f64 / pair_s
    );
    println!(
        "serial {} + {} tokens in {:.2}s = {:.2} tok/s",
        sa,
        sb,
        serial_s,
        (sa + sb) as f64 / serial_s
    );
    println!("speedup {:.2}x", serial_s / pair_s);

    let common = |x: &[i32], y: &[i32]| -> usize {
        let mut k = 0;
        while k < x.len() && k < y.len() && x[k] == y[k] {
            k += 1;
        }
        k
    };
    let ca = common(&pa_out[..na], &sa_out[..sa]);
    let cb = common(&pb_out[..nb], &sb_out[..sb]);
    println!(
        "agreement: lane0 {}/{} lane1 {}/{} (first few: {:?} vs {:?})",
        ca,
        na.min(sa),
        cb,
        nb.min(sb),
        &pa_out[..na.min(4)],
        &sa_out[..sa.min(4)]
    );
    if ca < na.min(sa) || cb < nb.min(sb) {
        println!("lane0 pair {:?}", &pa_out[..na]);
        println!("lane0 solo {:?}", &sa_out[..sa]);
        println!("lane1 pair {:?}", &pb_out[..nb]);
        println!("lane1 solo {:?}", &sb_out[..sb]);
    }
}