use nexus::model::engine::{Engine, EngineConfig};
use nexus::model::model;
use nexus::model::sampler::sampler_defaults;
use nexus::model::tokenizer::Tokenizer;

#[test]
fn model_integration() {
    let path = match std::env::var("NEXUS_MODEL") {
        Ok(p) if !p.is_empty() => p,
        _ => {
            eprintln!("model_integration: no model supplied, skipping");
            return;
        }
    };

    let m = model::load(&path).expect("load");
    println!("{}", m.summary());
    let tok = Tokenizer::from_gguf(&m.gguf).expect("tokenizer");

    let expect_vi = [
        1001, 42504, 130287, 59735, 128324, 29974, 37915, 128521, 128685, 13,
    ];
    let expect_chat = [
        151644, 872, 198, 55, 258, 139548, 151645, 198, 151644, 77091, 198,
    ];
    let vi = "Thủ đô của Việt Nam là Hà Nội.";
    let chat = "<|im_start|>user\nXin chào<|im_end|>\n<|im_start|>assistant\n";
    let got_vi = tok.encode(vi.as_bytes(), true);
    println!(
        "tokenizer_ids_vi={}",
        if got_vi == expect_vi { "exact" } else { "DIFF" }
    );
    assert_eq!(got_vi, expect_vi, "tokenizer vi ids");
    let got_chat = tok.encode(chat.as_bytes(), true);
    println!(
        "tokenizer_ids_chat={}",
        if got_chat == expect_chat {
            "exact"
        } else {
            "DIFF"
        }
    );
    assert_eq!(got_chat, expect_chat, "tokenizer chat ids");

    let ids = tok.encode(vi.as_bytes(), true);
    let back = tok.decode(&ids);
    let back = &back[..back.len().saturating_sub(1)];
    println!(
        "tokenizer: {} ids; roundtrip={}",
        ids.len(),
        if back == vi.as_bytes() {
            "exact"
        } else {
            "DIFF"
        }
    );
    assert_eq!(back, vi.as_bytes());

    let vocab = m.vocab;
    let m2 = model::load(&path).expect("load2");
    let cfg = EngineConfig {
        context: 128,
        threads: 2,
        max_batch: 16,
        ..Default::default()
    };
    let mut e = Engine::create(m2, &cfg).expect("engine");
    let n_eval = ids.len().min(8);
    let mut logits = vec![0.0f32; vocab as usize];
    e.eval(&ids[..n_eval], 0, &mut logits).expect("eval");
    let finite = logits.iter().all(|v| v.is_finite());
    println!("eval: {} tokens, finite_logits={}", n_eval, finite as i32);
    assert!(finite, "logits finite");
    let best = (0..vocab as usize)
        .max_by(|&a, &b| logits[a].partial_cmp(&logits[b]).unwrap())
        .unwrap();
    println!("greedy_next={}", best);
    drop(e);

    if std::env::var("NEXUS_TEST_LOOKAHEAD").is_ok() {
        let prompt =
            "The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog";
        let pids = tok.encode(prompt.as_bytes(), true);
        let max_tokens = 8;
        let mut sp = sampler_defaults();
        sp.temperature = 0.0;
        sp.repetition_penalty = 1.0;

        let m0 = model::load(&path).expect("load0");
        let m1 = model::load(&path).expect("load1");
        let c0 = EngineConfig {
            context: 256,
            threads: 4,
            max_batch: 16,
            ..Default::default()
        };
        let c1 = EngineConfig {
            context: 256,
            threads: 4,
            max_batch: 16,
            lookahead: 8,
            max_candidates: 8,
            ..Default::default()
        };
        let mut e0 = Engine::create(m0, &c0).expect("e0");
        let mut e1 = Engine::create(m1, &c1).expect("e1");
        let mut base = vec![0i32; 64];
        let mut spec = vec![0i32; 64];
        let n_base = e0
            .generate(&pids, max_tokens, &sp, &mut base, None)
            .expect("base");
        let n_spec = e1
            .generate(&pids, max_tokens, &sp, &mut spec, None)
            .expect("spec");
        let same = n_base == n_spec && base[..n_base] == spec[..n_spec];
        println!(
            "lookahead_lossless={} base_tokens={} spec_tokens={} prompt_tokens={} spec_forwards={} base_forwards={} spec_proposed={} spec_accepted={}",
            if same { "exact" } else { "DIFF" },
            n_base,
            n_spec,
            pids.len(),
            e1.stat_forwards(),
            e0.stat_forwards(),
            e1.stat_proposed(),
            e1.stat_accepted()
        );
        assert!(same, "lookahead losslessness");
    }
}
