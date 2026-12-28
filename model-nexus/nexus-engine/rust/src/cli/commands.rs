use crate::api::http::{self, ServerConfig};
use crate::cli::args::{BenchArgs, Cmd, InfoArgs, MemArgs, RunArgs, ServeArgs, TokenizeArgs};
use crate::error::{log_set_level, LogLevel, NX_VERSION};
use crate::model::engine::{Engine, EngineConfig};
use crate::model::model::{self};
use crate::model::profile;
use crate::model::sampler::sampler_defaults;
use crate::model::tokenizer::{is_special_id, NX_TOKEN_IM_END, Tokenizer};
use crate::platform::basename;
use std::io::Write;

impl Cmd {
    pub fn run(self) -> i32 {
        match self {
            Cmd::Info(a) => cmd_info(a),
            Cmd::Tokenize(a) => cmd_tokenize(a),
            Cmd::Run(a) => cmd_run(a),
            Cmd::Bench(a) => cmd_bench(a),
            Cmd::Mem(a) => cmd_mem(a),
            Cmd::Serve(a) => cmd_serve(a),
            Cmd::Version => {
                println!("NEXUS {}", NX_VERSION);
                0
            }
        }
    }
}

fn cmd_info(a: InfoArgs) -> i32 {
    log_set_level(LogLevel::Warn);
    let m = match load_model("info", &a.model) {
        Ok(m) => m,
        Err(c) => return c,
    };
    print!("{}", m.summary());
    let g = &m.gguf;
    println!(
        "gguf_version={} alignment={} data_offset={} kv={} tensors={}",
        g.version, g.alignment, g.data_offset, g.n_kv, g.n_tensors
    );
    match Tokenizer::from_gguf(&m.gguf) {
        Ok(tok) => println!(
            "tokenizer_vocab={} eos=<|im_end|:{}",
            tok.vocab_size(),
            NX_TOKEN_IM_END
        ),
        Err(e) => println!("tokenizer: {}", e.msg),
    }
    0
}

fn cmd_tokenize(a: TokenizeArgs) -> i32 {
    let m = match load_model("tokenize", &a.model) {
        Ok(m) => m,
        Err(c) => return c,
    };
    let tok = match load_tokenizer("tokenize", &m) {
        Ok(t) => t,
        Err(c) => return c,
    };
    let ids = tok.encode(a.text.as_bytes(), true);
    print!("ids:");
    for id in &ids {
        print!(" {}", id);
    }
    println!();
    let decoded = tok.decode(&ids);
    let decoded_str =
        String::from_utf8_lossy(&decoded[..decoded.len().saturating_sub(1)]).into_owned();
    println!("decoded: {}", decoded_str);
    println!(
        "roundtrip={}",
        if decoded_str == a.text {
            "exact"
        } else {
            "different"
        }
    );
    0
}

fn cmd_mem(a: MemArgs) -> i32 {
    log_set_level(LogLevel::Warn);
    let m = match load_model("mem", &a.model) {
        Ok(m) => m,
        Err(c) => return c,
    };
    let mut ctx = a.ctx.unwrap_or_else(|| crate::model::engine::default_context(&m));
    ctx = ctx.clamp(16, crate::model::engine::NEXUS_MAX_CONTEXT);
    let weights = m.gguf.map.len();
    let (kv, kv_dtype) = if m.ultra_kv_active && m.kv_compress_mode == "direct" {
        let slots = crate::model::ultra_kv::stored_tokens_for_context(
            ctx as usize,
            m.kv_compress_sink_tokens,
            m.kv_compress_recent_tokens,
            m.kv_compress_pool_stride.max(1),
        ) + m.kv_compress_pool_stride.max(1)
            + 1;
        let head_dim = m.head_dim as usize;
        let n_kv_heads = m.n_kv_heads as usize;
        let hpb = m.kv_compress_quant.packed_bytes(head_dim);
        let bs = match m.kv_compress_quant {
            crate::model::model::KvCompressQuant::Int4
            | crate::model::model::KvCompressQuant::Fp4
            | crate::model::model::KvCompressQuant::Nf4
            | crate::model::model::KvCompressQuant::Nf3 => 32.min(head_dim),
            crate::model::model::KvCompressQuant::Int2
            | crate::model::model::KvCompressQuant::Nf2 => 64.min(head_dim),
            _ => head_dim,
        };
        let bph = (head_dim + bs - 1) / bs;
        let per_slot = 2 * n_kv_heads * hpb + 2 * n_kv_heads * bph * 2 + 4;
        (
            m.n_layers as usize * slots * per_slot,
            m.kv_compress_quant.as_str(),
        )
    } else {
        (
            m.n_layers as usize
                * ctx as usize
                * m.n_kv_heads as usize
                * m.head_dim as usize
                * 2
                * (if a.kv_f32 {
                    4
                } else if a.kv_i8 {
                    1
                } else {
                    2
                }),
            if a.kv_f32 {
                "f32"
            } else if a.kv_i8 {
                "i8"
            } else {
                "f16"
            },
        )
    };
    let mb = if ctx < 256 { ctx } else { 256 } as usize;
    let mb = if crate::platform::mobile_profile() {
        mb.min(64)
    } else {
        mb
    };
    let mk = if m.n_experts > 0 {
        crate::error::nx_min_i(m.n_experts_used, m.n_experts)
    } else {
        0
    };
    let mk = if mk <= 0 { 1 } else { mk } as usize;
    let route_cap = mb * mk;
    let mut ffmax = crate::error::nx_max_i(
        m.ffn,
        if m.n_experts > 0 {
            m.moe_ffn * mk as i32
        } else {
            0
        },
    );
    ffmax = crate::error::nx_max_i(ffmax, if m.n_experts > 0 { m.moe_ffn } else { 0 });
    let per_token = 4 * m.hidden as usize
        + m.n_heads as usize * m.head_dim as usize
        + 2 * m.n_kv_heads as usize * m.head_dim as usize
        + 2 * ffmax as usize
        + mk * 2 * m.hidden as usize;
    let attn_ctx = if m.ultra_kv_active { 0 } else { ctx as usize };
    let scratch = (per_token * mb + 2 * attn_ctx + 2 * mb * mk + 2 * route_cap) * 4;
    println!("weights_mmap_mib={:.1}", weights as f64 / (1024.0 * 1024.0));
    println!(
        "context={} kv_mib={:.1} kv_dtype={}",
        ctx,
        kv as f64 / (1024.0 * 1024.0),
        kv_dtype
    );
    println!(
        "workspace_mib={:.1} prefill_chunk={}",
        scratch as f64 / (1024.0 * 1024.0),
        mb
    );
    println!(
        "total_estimate_mib={:.1}",
        (weights + kv + scratch) as f64 / (1024.0 * 1024.0)
    );
    0
}

fn build_chat_prompt(system: Option<&str>, user: Option<&str>) -> String {
    const DEFAULT_VN_SYS: &str = "Bạn là một người Việt Nam.";
    let usr = user.unwrap_or("Xin chào! Bạn là ai?");
    match system {
        Some(sys) => format!(
            "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
            sys, usr
        ),
        None => format!(
            "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
            DEFAULT_VN_SYS, usr
        ),
    }
}

fn cmd_run(a: RunArgs) -> i32 {
    log_set_level(LogLevel::Warn);
    let mut m = match load_model("run", &a.model) {
        Ok(m) => m,
        Err(c) => return c,
    };
    let prof = profile::resolve(m.moe_ffn, m.hidden, m.n_experts);
    profile::apply(&prof);
    if let Some(sc) = a.scoring {
        m.scoring = sc.to_scoring();
    }
    let tok = match load_tokenizer("run", &m) {
        Ok(t) => t,
        Err(c) => return c,
    };
    let use_prompt: String = if a.chat {
        build_chat_prompt(a.system.as_deref(), a.user.as_deref())
    } else {
        a.prompt.clone().unwrap_or_else(|| "Hello".to_string())
    };

    let max_tokens = a.max_tokens;
    let ids = tok.encode(use_prompt.as_bytes(), true);
    if ids.is_empty() {
        eprintln!("run: tokenization failed");
        return 1;
    }

    let cfg = EngineConfig {
        context: a.ctx,
        threads: if a.threads > 0 {
            a.threads
        } else {
            prof.threads.unwrap_or(0)
        },
        kv_f32: a.kv_f32,
        kv_i8: a.kv_i8,
        recency_rate: a.recency_rate,
        window: a.window,
        lookahead: a.lookahead,
        max_candidates: a.max_candidates,
        max_batch: prof.max_batch.unwrap_or(0),
        moe_top_k: a.moe_top_k,
        moe_min_weight: a.moe_min_weight,
        thermal_mode: a.thermal.to_mode(),
        max_temp_c: a.max_temp,
        ..Default::default()
    };
    let mut e = match create_engine("run", m, cfg) {
        Ok(e) => e,
        Err(c) => return c,
    };

    let mut sp = sampler_defaults();
    sp.temperature = a.temperature;
    sp.top_k = a.top_k;
    sp.top_p = a.top_p;
    sp.repetition_penalty = a.repeat_penalty;
    sp.seed = a.seed;
    sp.min_tokens = a.min_tokens;
    sp.eos_bias = a.eos_bias;
    sp.newline_bias = a.nl_bias;

    let mut out = vec![0i32; max_tokens.max(0) as usize];
    let mut stream_ids: Vec<i32> = Vec::with_capacity(max_tokens.max(0) as usize);
    let mut emitted = 0usize;
    {
        let tok_ref = &tok;
        let mut cb = |token: i32| -> bool {
            if stream_ids.len() >= max_tokens as usize
                || is_special_id(token)
            {
                return false;
            }
            stream_ids.push(token);
            let buf = tok_ref.decode_bytes(&stream_ids);
            if buf.len() > emitted {
                let upto = complete_utf8(&buf);
                if upto > emitted {
                    let stdout = std::io::stdout();
                    let mut lock = stdout.lock();
let _ = lock.write_all(&buf[emitted..upto]);
                let _ = lock.flush();
                if a.stream_lines {
                    let _ = lock.write_all(b"\n");
                    let _ = lock.flush();
                }
                emitted = upto;
                }
            }
            false
        };
        let generated = e.generate(&ids, max_tokens, &sp, &mut out, Some(&mut cb));
        println!();
        if let Err(err) = generated {
            eprintln!("run: {}", err.msg);
        }
    }
    let decode_s = e.last_decode_s();
    let temp_str = match (e.thermal_temp_c(), e.thermal_peak_c()) {
        (Some(cur), Some(peak)) => format!(
            " temp={:.1}C(peak {:.1}C) thermal={}",
            cur,
            peak,
            e.thermal_mode().as_str()
        ),
        _ => String::new(),
    };
    eprintln!(
        "\n[nexus] prompt={} generated={} prefill={:.3}s decode={:.3}s ({:.2} tok/s) kv={:.1} MiB ctx={} threads={}{}",
        e.last_prompt_tokens(),
        e.last_generated_tokens(),
        e.last_prefill_s(),
        decode_s,
        if decode_s > 0.0 {
            (e.last_generated_tokens() as f64 - 1.0).max(0.0) / decode_s
        } else {
            0.0
        },
        e.kv_bytes() as f64 / (1024.0 * 1024.0),
        e.context(),
        e.threads(),
        temp_str
    );
    0
}

fn cmd_bench(a: BenchArgs) -> i32 {
    log_set_level(LogLevel::Warn);
    let m = match load_model("bench", &a.model) {
        Ok(m) => m,
        Err(c) => return c,
    };
    let prof = profile::resolve(m.moe_ffn, m.hidden, m.n_experts);
    profile::apply(&prof);
    let tok = match load_tokenizer("bench", &m) {
        Ok(t) => t,
        Err(c) => return c,
    };
    let ids = tok.encode(a.prompt.as_bytes(), true);

    let cfg = EngineConfig {
        context: a.ctx,
        threads: if a.threads > 0 {
            a.threads
        } else {
            prof.threads.unwrap_or(0)
        },
        lookahead: a.lookahead,
        max_candidates: a.max_candidates,
        kv_f32: a.kv_f32,
        kv_i8: a.kv_i8,
        lanes: a.lanes,
        moe_top_k: a.moe_top_k,
        moe_min_weight: a.moe_min_weight,
        thermal_mode: a.thermal.to_mode(),
        max_temp_c: a.max_temp,
        ..Default::default()
    };
    let mut e = match create_engine("bench", m, cfg) {
        Ok(e) => e,
        Err(c) => return c,
    };
    let mut sp = sampler_defaults();
    sp.temperature = 0.0;
    let mut out = vec![0i32; a.tokens.max(0) as usize];
    let d0 = e.pool_dispatches();
    let total0 = crate::platform::time_now();
    let generated = e.generate(&ids, a.tokens, &sp, &mut out, None).unwrap_or(0);
    let total = crate::platform::time_now() - total0;
    let decode_s = e.last_decode_s();
    let disp = e.pool_dispatches() - d0;
    println!(
        "model={} ctx={} threads={} prompt_tokens={} generated={}",
        basename(&a.model),
        e.context(),
        e.threads(),
        ids.len(),
        generated
    );
    println!(
        "prefill_s={:.4} prefill_tok_s={:.2} decode_s={:.4} decode_tok_s={:.2} total_s={:.4} kv_mib={:.1}",
        e.last_prefill_s(),
        if e.last_prefill_s() > 0.0 {
            ids.len() as f64 / e.last_prefill_s()
        } else {
            0.0
        },
        decode_s,
        if decode_s > 0.0 {
            (generated as f64 - 1.0).max(0.0) / decode_s
        } else {
            0.0
        },
        total,
        e.kv_bytes() as f64 / (1024.0 * 1024.0)
    );
    let fw = e.stat_forwards();
    let tk = e.stat_tokens();
    let temp_str = match (e.thermal_temp_c(), e.thermal_peak_c()) {
        (Some(cur), Some(peak)) => format!(
            " temp_c={:.1} peak_c={:.1} thermal={} active_threads={} cool_s={:.3}",
            cur,
            peak,
            e.thermal_mode().as_str(),
            e.active_threads(),
            e.thermal_pause_s()
        ),
        _ => String::new(),
    };
    println!(
        "forwards={} tokens={} tokens_per_forward={:.2} pool_dispatches={} dispatches_per_token={:.1} proposed={} accepted={}{}",
        fw,
        tk,
        if fw > 0 { tk as f64 / fw as f64 } else { 0.0 },
        disp,
        if tk > 0 { disp as f64 / tk as f64 } else { 0.0 },
        e.stat_proposed(),
        e.stat_accepted(),
        temp_str
    );
    0
}


fn cmd_serve(a: ServeArgs) -> i32 {
    log_set_level(if a.verbose {
        LogLevel::Info
    } else {
        LogLevel::Warn
    });
    let m = match load_model("serve", &a.model) {
        Ok(m) => m,
        Err(c) => return c,
    };
    let prof = profile::resolve(m.moe_ffn, m.hidden, m.n_experts);
    profile::apply(&prof);
    let cfg = ServerConfig {
        host: a.host.clone(),
        port: a.port,
        context: a.ctx,
        threads: if a.threads > 0 {
            a.threads
        } else {
            prof.threads.unwrap_or(0)
        },
        max_batch: if a.max_batch > 0 {
            a.max_batch
        } else {
            prof.max_batch.unwrap_or(a.max_batch)
        },
        lanes: a.lanes,
        model_name: a
            .name
            .clone()
            .unwrap_or_else(|| basename(&a.model).to_string()),
        verbose: a.verbose,
        thermal_mode: a.thermal.to_mode(),
        max_temp_c: a.max_temp,
    };
    match http::run(m, &cfg) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("serve: {}", e.msg);
            1
        }
    }
}

fn complete_utf8(s: &[u8]) -> usize {
    let len = s.len();
    let mut i = len;
    let mut back = 0usize;
    while i > 0 && back < 4 {
        let c = s[i - 1];
        if (c & 0xC0) == 0x80 {
            i -= 1;
            back += 1;
            continue;
        }
        if c < 0x80 {
            return len - back;
        }
        let need = if (c & 0xE0) == 0xC0 {
            2
        } else if (c & 0xF0) == 0xE0 {
            3
        } else if (c & 0xF8) == 0xF0 {
            4
        } else {
            return len - back;
        };
        if 1 + back < need {
            return len - back - 1;
        }
        return len;
    }
    len
}

fn load_model(tag: &str, path: &str) -> Result<model::Model, i32> {
    match model::load(path) {
        Ok(m) => Ok(m),
        Err(e) => {
            eprintln!("{}: {}", tag, e.msg);
            Err(1)
        }
    }
}

fn load_tokenizer(tag: &str, m: &model::Model) -> Result<Tokenizer, i32> {
    match Tokenizer::from_gguf(&m.gguf) {
        Ok(t) => Ok(t),
        Err(e) => {
            eprintln!("{}: {}", tag, e.msg);
            Err(1)
        }
    }
}

fn create_engine(tag: &str, m: model::Model, cfg: EngineConfig) -> Result<Engine, i32> {
    match Engine::create(m, &cfg) {
        Ok(e) => Ok(e),
        Err(e) => {
            eprintln!("{}: {}", tag, e.msg);
            Err(1)
        }
    }
}

