use crate::core::kernels;
use crate::core::simd as nsimd;
use crate::core::ops::{
    can_quantize_padded, matmul, matmul_accumulate, matmul_accumulate_bias,
    matmul_accumulate_padded, matmul_add_bias, matmul_batch, matmul_batch_padded, matmul_padded,
    MatmulJob,
};
use crate::core::quant::{dequantize_row, dequantize_tensor};
use crate::core::tensor::{tensor_row_size, Tensor};
use crate::error::*;
use crate::model::lookahead::Ngram;
use crate::model::model::{Model, Scoring};
use crate::model::sampler::{sample_buf, SampleBuf, SamplerParams};
use crate::model::tokenizer::{NX_TOKEN_ENDOFTEXT, NX_TOKEN_IM_END};
use crate::model::ultra_kv::{
    direct_turbo_attend, ultra_kv_attend, DirectTurboKvState, UltraKvState,
};
use crate::platform::{
    available_memory_bytes, big_cores, mobile_profile, physical_cores, time_now,
    total_memory_bytes, Pool, ThermalGovernor, ThermalMode,
};
use smallvec::SmallVec;
use std::os::raw::c_void;

const NX_KV_PAGE: usize = 16;

pub const NEXUS_MAX_CONTEXT: i32 = 1_000_000;

pub fn default_context(m: &Model) -> i32 {
    let base = if m.ultra_kv_active && m.kv_compress_pool_stride > 1 {
        NEXUS_MAX_CONTEXT
    } else {
        nx_min_i(m.context_length, 4096)
    };
    if mobile_profile() {
        let gib = 1024 * 1024 * 1024u64;
        let cap = match total_memory_bytes() {
            Some(t) if t >= 6 * gib => 4096,
            Some(t) if t >= 3 * gib => 2048,
            Some(_) => 1024,
            None => 2048,
        };
        return nx_min_i(base, cap).max(256);
    }
    if cfg!(target_arch = "aarch64") {
        if let Some(avail) = available_memory_bytes() {
            if avail < 3 * 1024 * 1024 * 1024 && base > 2048 {
                return 2048;
            }
        }
    }
    base
}

pub const MAX_TRACE_TOKENS: usize = 64;

#[derive(Clone)]
pub struct AttentionTrace {
    pub tokens: Vec<i32>,
    pub n_layers: usize,
    pub n_heads: usize,
    pub weights: Vec<f32>,
    pub layer_is_moe: Vec<bool>,
    pub layer_attn_norm: Vec<f32>,
    pub layer_resid_norm: Vec<f32>,
    pub layer_moe_w: Vec<Vec<f32>>,
    pub top_next: Vec<(i32, f32)>,
    pub trace_ms: f64,
}

#[derive(Clone, Copy)]
pub struct EngineConfig {
    pub context: i32,
    pub threads: i32,
    pub max_batch: i32,
    pub kv_f32: bool,
    pub kv_i8: bool,
    pub recency_rate: f32,
    pub window: i32,
    pub lookahead: i32,
    pub max_candidates: i32,
    pub lanes: i32,
    pub moe_top_k: i32,
    pub moe_min_weight: f32,
    pub thermal_mode: ThermalMode,
    pub max_temp_c: f32,
}

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            context: 0,
            threads: 0,
            max_batch: 0,
            kv_f32: false,
            kv_i8: false,
            recency_rate: 0.0,
            window: 0,
            lookahead: 2,
            max_candidates: 0,
            lanes: 1,
            moe_top_k: 0,
            moe_min_weight: 0.0,
            thermal_mode: ThermalMode::Auto,
            max_temp_c: 0.0,
        }
    }
}

enum KvCache {
    F16(Vec<u16>),
    F32(Vec<f32>),
    I8(Vec<u8>),
}

impl KvCache {
    fn new(elems: usize, f32: bool, i8: bool) -> KvCache {
        if i8 {
            KvCache::I8(vec![0; elems])
        } else if f32 {
            KvCache::F32(vec![0.0; elems])
        } else {
            KvCache::F16(vec![0; elems])
        }
    }
    #[inline]
    fn as_u8(&self) -> *const u8 {
        match self {
            KvCache::F16(v) => v.as_ptr() as *const u8,
            KvCache::F32(v) => v.as_ptr() as *const u8,
            KvCache::I8(v) => v.as_ptr() as *const u8,
        }
    }
    #[inline]
    fn as_u8_mut(&mut self) -> *mut u8 {
        match self {
            KvCache::F16(v) => v.as_mut_ptr() as *mut u8,
            KvCache::F32(v) => v.as_mut_ptr() as *mut u8,
            KvCache::I8(v) => v.as_mut_ptr() as *mut u8,
        }
    }
}

struct Prof {
    qkv: f64,
    attn: f64,
    attn_prep: f64,
    attn_disp: f64,
    attn_store: f64,
    mlp: f64,
    moe: f64,
    lm: f64,
    moe_route: f64,
    moe_gateup: f64,
    moe_down: f64,
    moe_axpy: f64,
    layers: i32,
}

pub struct Engine {
    ggml: Option<crate::core::ggml_ops::GgmlBackend>,
    pub m: Model,
    pool: Option<Pool>,
    no_batch: bool,
    profile: bool,
    prof: Prof,
    ctx: i32,
    max_batch: i32,
    kv_f32: bool,
    kv_i8: bool,
    kv_len: i32,
    kv_dim: usize,
    kv_elems: usize,
    k_cache: KvCache,
    v_cache: KvCache,
    k_scale: Vec<f32>,
    v_scale: Vec<f32>,
    n_pages: usize,
    n_lanes: usize,
    lane_stride: usize,
    pos_buf: Vec<i32>,
    lane_buf: Vec<u8>,
    k_pages: Vec<u32>,
    k_norm: Vec<f32>,
    free_pages: Vec<u32>,
    free_count: usize,
    free_cap: usize,
    next_page: u32,
    scratch: Vec<f32>,
    route_cap: usize,
    down_pad: Option<Vec<f32>>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    rope_inv_freq: Vec<f32>,
    moe_k: i32,
    moe_min_weight: f32,
    window: i32,
    recency_rate: f32,
    lookahead: i32,
    max_candidates: i32,

    w_norm1: Vec<f32>,
    w_norm2: Vec<f32>,
    w_final: Vec<f32>,
    w_bq: Vec<f32>,
    w_bk: Vec<f32>,
    w_bv: Vec<f32>,
    w_bo: Vec<f32>,
    w_lens: Vec<f32>,
    w_lens_t: Vec<f32>,
    w_lgate: Vec<f32>,
    lens_is_identity: Vec<bool>,
    w_ltemp: Vec<f32>,
    lens_head_gate: Vec<f32>,
    lens_head_dev: Vec<f32>,
    lens_layer_off_diag: Vec<f32>,
    lens_head_q_delta: Vec<f32>,
    lens_head_attn_norm: Vec<f32>,
    lens_head_tier_mass: Vec<[f32; 3]>,
    lens_layer_resid_norm: Vec<f32>,
    lens_layer_moe_w: Vec<f32>,
    lens_q_delta_valid: bool,
    trace_buf: Vec<f32>,
    trace_start: usize,
    trace_len: usize,
    last_trace: Option<AttentionTrace>,
    trace_sink: Option<Box<dyn Fn(&AttentionTrace) + Send>>,
    w_proto: Vec<f32>,
    w_gain: Vec<f32>,
    w_route: Vec<f32>,
    w_pnorm: Vec<f32>,
    w_gexp: Vec<f32>,

    prefix_tokens: Vec<i32>,
    prefix_len: usize,
    prefix_logits_len: usize,
    prefix_logits: Vec<f32>,

    last_prefill_s: f64,
    last_decode_s: f64,
    last_prompt_tokens: i32,
    last_generated_tokens: i32,

    stat_forwards: u64,
    stat_tokens: u64,
    stat_proposed: u64,
    stat_accepted: u64,

    sample_buf: SampleBuf,

    ultra_kv: Option<UltraKvState>,
    direct_kv: Option<DirectTurboKvState>,
    thermal: ThermalGovernor,

    #[cfg(feature = "candle")]
    candle: Option<crate::core::candle_ops::Candle>,
}

#[inline]
fn sigmoidf_local(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

unsafe fn alloc_f32_tensor(t: &Tensor) -> NxResult<Vec<f32>> {
    let n = t.n_elements as usize;
    let mut buf = vec![0.0f32; n];
    dequantize_tensor(t, buf.as_mut_ptr());
    Ok(buf)
}

unsafe fn prefault_worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const PrefaultArgs);
    let pages = a.size / a.page;
    let chunk = (pages + nthreads - 1) / nthreads;
    let start = tid * chunk;
    let end = nx_min(pages, start + chunk);
    for p in start..end {
        std::ptr::read_volatile(a.base.add(p * a.page));
    }
}
struct PrefaultArgs {
    base: *const u8,
    page: usize,
    size: usize,
}

impl Engine {
    pub fn create(model: Model, cfg: &EngineConfig) -> NxResult<Engine> {
        crate::core::simd::init();
        if model.hidden > 8192 || model.head_dim > 512 {
            return Err(NxError::format(
                "model dimensions exceed this build's limits (hidden<=8192, head_dim<=512)",
            ));
        }
        let no_batch = std::env::var("NEXUS_NO_BATCH").is_ok();
        let profile = std::env::var("NEXUS_PROFILE")
            .map(|v| !v.is_empty() && v != "0")
            .unwrap_or(false);

        let mobile = mobile_profile();
        let mut ctx = if cfg.context > 0 {
            cfg.context
        } else {
            default_context(&model)
        };
        if ctx > NEXUS_MAX_CONTEXT {
            ctx = NEXUS_MAX_CONTEXT;
        }
        if ctx < 16 {
            ctx = 16;
        }
        let phys = physical_cores().max(1);
        let threads = if cfg.threads > 0 {
            cfg.threads
        } else if mobile {
            big_cores().clamp(1, 6) as i32
        } else {
            let avail = std::thread::available_parallelism()
                .map(|n| n.get() as i32)
                .unwrap_or(phys);
            let t = phys.min(avail);
            t.clamp(1, 16)
        };

        if mobile {
            crate::log_info!(
                "mobile profile: ctx={} threads={} (big cores, cap 6; override any knob with its flag / NEXUS_MOBILE=0)",
                ctx,
                threads
            );
        }
        let kv_f32 = cfg.kv_f32;
        let max_candidates = if cfg.max_candidates > 0 {
            cfg.max_candidates
        } else {
            8
        };
        let max_candidates = if mobile {
            max_candidates.min(4)
        } else {
            max_candidates
        };
        let env_moe_k = std::env::var("NEXUS_MOE_TOP_K")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(0);
        let req_moe_k = if cfg.moe_top_k > 0 { cfg.moe_top_k } else { env_moe_k };
        let moe_k = if model.n_experts > 0 {
            let base_k = nx_min_i(model.n_experts_used, model.n_experts);
            if req_moe_k > 0 && req_moe_k < base_k {
                req_moe_k
            } else {
                base_k
            }
        } else {
            0
        };
        let moe_min_weight = if cfg.moe_min_weight > 0.0 {
            cfg.moe_min_weight
        } else {
            std::env::var("NEXUS_MOE_MIN_WEIGHT")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.0)
        };
        let mk = if moe_k > 0 { moe_k } else { 1 };
        let kv_dim = model.n_kv_heads as usize * model.head_dim as usize;
        let n_pages = (ctx as usize + NX_KV_PAGE - 1) / NX_KV_PAGE;
        let mut n_lanes = if cfg.lanes > 1 { cfg.lanes as usize } else { 1 };
        if mobile && n_lanes > 1 {
            crate::log_info!(
                "mobile: forcing KV lanes {} -> 1 (set --lanes only off-phone)",
                n_lanes
            );
            n_lanes = 1;
        }
        while n_lanes > 1 {
            let bytes = n_lanes
                * model.n_layers as usize
                * n_pages
                * NX_KV_PAGE
                * kv_dim
                * if kv_f32 { 4 } else { 2 };
            if bytes <= (1usize << 30) {
                break;
            }
            n_lanes -= 1;
        }
        let lane_stride = model.n_layers as usize * n_pages;
        let ultra_active = model.ultra_kv_active;
        let kv_elems = if ultra_active {
            0
        } else {
            n_lanes * model.n_layers as usize * n_pages * NX_KV_PAGE * kv_dim
        };

        let kv_i8 = cfg.kv_i8 && !kv_f32;
        let k_cache = KvCache::new(kv_elems, kv_f32, kv_i8);
        let v_cache = KvCache::new(kv_elems, kv_f32, kv_i8);
        let k_pages = if ultra_active {
            Vec::new()
        } else {
            vec![u32::MAX; n_lanes * lane_stride]
        };
        let k_norm = if ultra_active {
            Vec::new()
        } else {
            vec![
                0.0f32;
                n_lanes * model.n_layers as usize * n_pages * NX_KV_PAGE * model.n_kv_heads as usize
            ]
        };
        let scale_len = if ultra_active {
            0
        } else {
            n_lanes * model.n_layers as usize * n_pages * NX_KV_PAGE * model.n_kv_heads as usize
        };
        let k_scale = vec![0.0f32; scale_len];
        let v_scale = vec![0.0f32; scale_len];
        let free_cap = if ultra_active { 0 } else { n_lanes * lane_stride };
        let free_pages = vec![0u32; free_cap];

        let pool =
            Pool::create(threads).map_err(|_| NxError::new(NX_ERR, "cannot create thread pool"))?;
        let base_spin = pool.base_spin_iters();
        let thermal_mode = if mobile
            && cfg.thermal_mode == ThermalMode::Auto
            && std::env::var_os("NEXUS_THERMAL").is_none()
        {
            crate::log_info!("mobile: thermal auto -> cool (phone heat ceiling)");
            ThermalMode::Cool
        } else {
            cfg.thermal_mode
        };
        let governor_phys = if mobile { big_cores() } else { phys as usize };
        let thermal = ThermalGovernor::new(
            thermal_mode,
            cfg.max_temp_c,
            threads as usize,
            governor_phys,
            base_spin,
        );
        let pool_opt = Some(pool);
        thermal.apply_to_pool(&pool_opt);
        if thermal.mode() != ThermalMode::Off {
            crate::log_info!(
                "thermal governor: mode={} sensor={} target={:.0}C active_threads={}/{}",
                thermal.mode().as_str(),
                thermal.sensor_name(),
                thermal.target_c(),
                thermal.active_threads(),
                threads
            );
        }
        let vocab_size = model.vocab as usize;

        #[cfg(feature = "candle")]
        let candle = if crate::core::candle_ops::is_enabled() {
            Some(crate::core::candle_ops::Candle::new().map_err(|_| {
                NxError::new(NX_ERR, "cannot init candle backend")
            })?)
        } else {
            None
        };
        #[cfg(feature = "candle")]
        let candle_on = candle.is_some();
        #[cfg(not(feature = "candle"))]
        let candle_on = false;

        let ggml = if !candle_on && crate::core::ggml_ops::is_enabled() {
            crate::core::ggml_ops::GgmlBackend::for_model(&model, threads as usize)
        } else {
            None
        };
        if ggml.is_some() {
            if let Some(ref p) = pool_opt {
                if std::env::var_os("NEXUS_POOL_SPIN").is_none() {
                    p.set_spin_iters(32);
                }
            }
        }

        let mut e = Engine {
            ggml,
            m: model,
            pool: pool_opt,
            no_batch,
            profile,
            prof: Prof {
                qkv: 0.0,
                attn: 0.0,
                attn_prep: 0.0,
                attn_disp: 0.0,
                attn_store: 0.0,
                mlp: 0.0,
                moe: 0.0,
                lm: 0.0,
                moe_route: 0.0,
                moe_gateup: 0.0,
                moe_down: 0.0,
                moe_axpy: 0.0,
                layers: 0,
            },
            ctx,
            max_batch: 0,
            kv_f32,
            kv_i8,
            kv_len: 0,
            kv_dim,
            kv_elems,
            k_cache,
            v_cache,
            k_scale,
            v_scale,
            n_pages,
            n_lanes,
            lane_stride,
            pos_buf: Vec::new(),
            lane_buf: Vec::new(),
            k_pages,
            k_norm,
            free_pages,
            free_count: 0,
            free_cap,
            next_page: 0,
            scratch: Vec::new(),
            route_cap: 0,
            down_pad: None,
            rope_cos: Vec::new(),
            rope_sin: Vec::new(),
            rope_inv_freq: Vec::new(),
            moe_k,
            moe_min_weight,
            window: cfg.window,
            recency_rate: cfg.recency_rate,
            lookahead: cfg.lookahead,
            max_candidates,
            w_norm1: Vec::new(),
            w_norm2: Vec::new(),
            w_final: Vec::new(),
            w_bq: Vec::new(),
            w_bk: Vec::new(),
            w_bv: Vec::new(),
            w_bo: Vec::new(),
            w_lens: Vec::new(),
            w_lens_t: Vec::new(),
            w_lgate: Vec::new(),
            lens_is_identity: Vec::new(),
            w_ltemp: Vec::new(),
            lens_head_gate: Vec::new(),
            lens_head_dev: Vec::new(),
            lens_layer_off_diag: Vec::new(),
            lens_head_q_delta: Vec::new(),
            lens_head_attn_norm: Vec::new(),
            lens_head_tier_mass: Vec::new(),
            lens_layer_resid_norm: Vec::new(),
            lens_layer_moe_w: Vec::new(),
            lens_q_delta_valid: false,
            trace_buf: Vec::new(),
            trace_start: 0,
            trace_len: 0,
            last_trace: None,
            trace_sink: None,
            w_proto: Vec::new(),
            w_gain: Vec::new(),
            w_route: Vec::new(),
            w_pnorm: Vec::new(),
            w_gexp: Vec::new(),
            prefix_tokens: Vec::new(),
            prefix_len: 0,
            prefix_logits_len: 0,
            prefix_logits: Vec::new(),
            last_prefill_s: 0.0,
            last_decode_s: 0.0,
            last_prompt_tokens: 0,
            last_generated_tokens: 0,
            stat_forwards: 0,
            stat_tokens: 0,
            stat_proposed: 0,
            stat_accepted: 0,
            sample_buf: SampleBuf::new(vocab_size),
            ultra_kv: None,
            direct_kv: None,
            thermal,
            #[cfg(feature = "candle")]
            candle,
        };

        let ggml_repacked = e.ggml.as_ref().map(|g| g.is_repacked()).unwrap_or(false);
        if mobile && !e.m.gguf.map.is_empty() {
            crate::log_info!(
                "mobile: skipping {:.0} MiB weight prefault (lazy paging)",
                e.m.gguf.map.len() as f64 / (1024.0 * 1024.0)
            );
        } else if !e.m.gguf.map.is_empty() && !ggml_repacked {
            let t0 = time_now();
            let populated = e.m.gguf.map.populate_read();
            if !populated {
                e.m.gguf.map.will_need();
                let pf = PrefaultArgs {
                    base: e.m.gguf.map.as_ptr(),
                    page: crate::platform::page_size(),
                    size: e.m.gguf.map.len(),
                };
                let pool_ref = e.pool.as_ref().unwrap();
                unsafe { pool_ref.parallel(prefault_worker, &pf as *const PrefaultArgs as *const u8) };
            }
            crate::log_info!(
                "prefaulted {:.0} MiB of weights in {:.2}s ({} threads, {})",
                e.m.gguf.map.len() as f64 / (1024.0 * 1024.0),
                time_now() - t0,
                threads,
                if populated {
                    "MADV_POPULATE_READ"
                } else {
                    "page touch"
                }
            );
        }

        let mut mb = if cfg.max_batch > 0 {
            cfg.max_batch
        } else {
            256
        };
        if mb > ctx {
            mb = ctx;
        }
        if mb > 1024 {
            mb = 1024;
        }
        if mobile && mb > 64 {
            mb = 64;
        }
        e.max_batch = mb;
        if e.m.ultra_kv_active {
            if e.m.kv_compress_mode == "direct" {
                let dkv = DirectTurboKvState::new(&e.m, ctx as usize, n_lanes);
                crate::log_info!(
                    "Direct TurboQuant KV active: quant={} hadamard={} stride={} slots={} kv={:.2} MiB",
                    dkv.quant.as_str(),
                    dkv.hadamard,
                    dkv.pool_stride,
                    dkv.max_slots,
                    dkv.total_bytes() as f64 / (1024.0 * 1024.0)
                );
                e.direct_kv = Some(dkv);
            } else {
                let ukv = UltraKvState::new(&e.m, ctx as usize, n_lanes, mb as usize)?;
                crate::log_info!(
                    "Ultra-KV active: d_c={} quant={} hadamard={} unit_norm={} group={} stride={} slots={} kv={:.2} MiB",
                    ukv.d_c,
                    ukv.quant.as_str(),
                    ukv.hadamard,
                    ukv.unit_norm,
                    ukv.group_size,
                    ukv.pool_stride,
                    ukv.max_slots,
                    ukv.total_bytes() as f64 / (1024.0 * 1024.0)
                );
                e.ultra_kv = Some(ukv);
            }
        }

        e.route_cap = mb as usize * mk as usize;
        if e.m.ffn_pad != e.m.ffn || e.m.moe_ffn_pad != e.m.moe_ffn {
            let cols = nx_max_i(e.m.ffn_pad, e.m.moe_ffn_pad) as usize;
            e.down_pad = Some(vec![0.0f32; e.route_cap * cols]);
        }
        let mut ffmax = nx_max_i(
            e.m.ffn,
            if e.m.n_experts > 0 {
                e.m.moe_ffn * mk
            } else {
                0
            },
        );
        ffmax = nx_max_i(ffmax, if e.m.n_experts > 0 { e.m.moe_ffn } else { 0 });
        let per_token = (4 * e.m.hidden as usize
            + e.m.n_heads as usize * e.m.head_dim as usize
            + 2 * e.m.n_kv_heads as usize * e.m.head_dim as usize
            + 2 * ffmax as usize
            + mk as usize * 2 * e.m.hidden as usize) as usize;
        let group = e.m.n_heads as usize / e.m.n_kv_heads as usize;
        let attn_ctx = if e.m.ultra_kv_active { 0 } else { ctx as usize };
        let tq = if attn_ctx > 0 {
            attn_tile(group, attn_ctx)
        } else {
            0
        };
        let scratch_floats = per_token * mb as usize
            + (tq * group + 1) * threads as usize * attn_ctx
            + tq * threads as usize * group * e.m.head_dim as usize
            + 2 * mb as usize * mk as usize
            + 2 * e.route_cap;
        e.scratch = vec![0.0f32; scratch_floats];

        let rope_floats = mb as usize * (e.m.head_dim as usize / 2);
        e.rope_cos = vec![0.0f32; rope_floats];
        e.rope_sin = vec![0.0f32; rope_floats];
        e.rope_inv_freq = crate::core::ops::rope_inv_freq(e.m.head_dim as usize, e.m.rope_theta);

        e.prefix_tokens = vec![0i32; ctx as usize];
        e.prefix_logits = vec![0.0f32; e.m.vocab as usize];

        unsafe {
            prepare_weights(&mut e as *mut Engine)?;
        }
        e.reset();
        Ok(e)
    }

    pub fn reset(&mut self) {
        let n = self.m.n_layers as usize * self.n_pages;
        self.kv_len = 0;
        self.next_page = 0;
        self.free_count = 0;
        for p in self.k_pages.iter_mut() {
            *p = u32::MAX;
        }
        if let Some(u) = self.ultra_kv.as_mut() {
            u.reset();
        }
        if let Some(d) = self.direct_kv.as_mut() {
            d.reset();
        }
        self.prefix_len = 0;
        self.prefix_logits_len = 0;
        self.last_prefill_s = 0.0;
        self.last_decode_s = 0.0;
        self.last_prompt_tokens = 0;
        self.last_generated_tokens = 0;
        self.stat_forwards = 0;
        self.stat_tokens = 0;
        self.stat_proposed = 0;
        self.stat_accepted = 0;
        self.lens_head_q_delta.fill(0.0);
        self.lens_head_attn_norm.fill(0.0);
        self.lens_head_tier_mass.fill([0.0; 3]);
        self.lens_layer_resid_norm.fill(0.0);
        self.lens_layer_moe_w.fill(0.0);
        self.lens_q_delta_valid = false;
        self.trace_buf.clear();
        self.trace_start = 0;
        self.trace_len = 0;
        self.thermal.reset_stats();
        let _ = n;
    }

    pub fn context(&self) -> i32 {
        self.ctx
    }
    pub fn threads(&self) -> usize {
        self.pool.as_ref().map(|p| p.threads()).unwrap_or(1)
    }
    pub fn active_threads(&self) -> usize {
        self.pool.as_ref().map(|p| p.active_threads()).unwrap_or(1)
    }
    pub fn thermal_mode(&self) -> ThermalMode {
        self.thermal.mode()
    }
    pub fn thermal_temp_c(&self) -> Option<f32> {
        self.thermal.last_temp_c()
    }
    pub fn thermal_peak_c(&self) -> Option<f32> {
        self.thermal.peak_temp_c()
    }
    pub fn thermal_pause_s(&self) -> f64 {
        self.thermal.total_pause_s()
    }
    pub fn kv_bytes(&self) -> usize {
        if let Some(u) = &self.ultra_kv {
            return u.total_bytes();
        }
        if let Some(d) = &self.direct_kv {
            return d.total_bytes();
        }
        2 * self.kv_elems
            * if self.kv_f32 {
                4
            } else if self.kv_i8 {
                1
            } else {
                2
            }
    }
    pub fn kv_len(&self) -> i32 {
        self.kv_len
    }
    pub fn last_prefill_s(&self) -> f64 {
        self.last_prefill_s
    }
    pub fn last_decode_s(&self) -> f64 {
        self.last_decode_s
    }
    pub fn last_prompt_tokens(&self) -> i32 {
        self.last_prompt_tokens
    }
    pub fn last_generated_tokens(&self) -> i32 {
        self.last_generated_tokens
    }
    pub fn stat_forwards(&self) -> u64 {
        self.stat_forwards
    }
    pub fn stat_tokens(&self) -> u64 {
        self.stat_tokens
    }

    pub fn last_trace(&self) -> Option<&AttentionTrace> {
        self.last_trace.as_ref()
    }

    pub fn set_trace_sink(&mut self, sink: Option<Box<dyn Fn(&AttentionTrace) + Send>>) {
        self.trace_sink = sink;
    }

    fn build_trace(
        &self,
        prompt: &[i32],
        weights: Vec<f32>,
        logits: &[f32],
        trace_ms: f64,
    ) -> AttentionTrace {
        let n_layers = self.m.n_layers as usize;
        let n_heads = self.m.n_heads as usize;
        let n_exp = self.m.n_experts as usize;
        let mut layer_is_moe = Vec::with_capacity(n_layers);
        let mut layer_attn_norm = Vec::with_capacity(n_layers);
        let mut layer_resid_norm = Vec::with_capacity(n_layers);
        let mut layer_moe_w = Vec::with_capacity(n_layers);
        for li in 0..n_layers {
            let is_moe = self.m.layers[li].is_moe;
            layer_is_moe.push(is_moe);
            let mut sq = 0.0f32;
            for h in 0..n_heads {
                let an = self
                    .lens_head_attn_norm
                    .get(li * n_heads + h)
                    .copied()
                    .unwrap_or(0.0);
                sq += an * an;
            }
            layer_attn_norm.push(sq.sqrt());
            layer_resid_norm.push(self.lens_layer_resid_norm.get(li).copied().unwrap_or(0.0));
            if is_moe && n_exp > 0 {
                let s = li * n_exp;
                let e = (s + n_exp).min(self.lens_layer_moe_w.len());
                layer_moe_w.push(self.lens_layer_moe_w[s..e].to_vec());
            } else {
                layer_moe_w.push(Vec::new());
            }
        }

        let mut max_l = f32::NEG_INFINITY;
        for &v in logits {
            if v > max_l {
                max_l = v;
            }
        }
        let mut sum_exp = 0.0f64;
        let mut top: Vec<(i32, f32)> = Vec::with_capacity(9);
        for (id, &v) in logits.iter().enumerate() {
            let e = (v - max_l).exp();
            sum_exp += e as f64;
            if top.len() < 8 || v > top.last().unwrap().1 {
                let pos = top
                    .iter()
                    .position(|&(_, tv)| v > tv)
                    .unwrap_or(top.len());
                top.insert(pos, (id as i32, v));
                if top.len() > 8 {
                    top.pop();
                }
            }
        }
        let inv_sum = if sum_exp > 0.0 {
            1.0 / sum_exp
        } else {
            0.0
        };
        let top_next: Vec<(i32, f32)> = top
            .into_iter()
            .map(|(id, v)| (id, (((v - max_l).exp() as f64) * inv_sum) as f32))
            .collect();

        AttentionTrace {
            tokens: prompt.to_vec(),
            n_layers,
            n_heads,
            weights,
            layer_is_moe,
            layer_attn_norm,
            layer_resid_norm,
            layer_moe_w,
            top_next,
            trace_ms,
        }
    }

    pub fn trace_prompt(&mut self, ids: &[i32]) -> NxResult<&AttentionTrace> {
        if ids.is_empty() {
            return Err(NxError::inval("empty prompt for trace"));
        }
        let n = ids.len().min(MAX_TRACE_TOKENS).min(self.ctx as usize);
        let slice = &ids[..n];
        self.reset();
        let nl = self.m.n_layers as usize;
        let nh = self.m.n_heads as usize;
        let vocab = self.m.vocab as usize;
        let mut logits = vec![0.0f32; vocab];
        self.trace_buf = vec![0.0f32; nl * nh * n * n];
        self.trace_start = 0;
        self.trace_len = n;
        let t0 = time_now();
        let rc = self.eval(slice, 0, &mut logits);
        let elapsed_ms = (time_now() - t0) * 1000.0;
        let weights = std::mem::take(&mut self.trace_buf);
        self.trace_start = 0;
        self.trace_len = 0;
        rc?;
        self.last_prefill_s = elapsed_ms / 1000.0;
        self.last_prompt_tokens = n as i32;
        self.prefix_tokens[..n].copy_from_slice(slice);
        self.prefix_logits[..vocab].copy_from_slice(&logits[..vocab]);
        self.prefix_len = n;
        self.prefix_logits_len = n;
        self.last_trace = Some(self.build_trace(slice, weights, &logits, elapsed_ms));
        Ok(self.last_trace.as_ref().unwrap())
    }

    pub fn lens_snapshot_json(&self) -> String {
        use std::fmt::Write as _;

        let m = &self.m;
        let n_layers = m.n_layers as usize;
        let n_heads = m.n_heads as usize;
        let n_kv = m.n_kv_heads as usize;
        let gqa_group = if n_kv > 0 { n_heads / n_kv } else { 1 };
        let scoring = match m.scoring {
            Scoring::Dot => "dot",
            Scoring::Angular => "angular",
            Scoring::LensDot => "lens_dot",
        };
        let active_lens_layers = self
            .lens_is_identity
            .iter()
            .filter(|&&is_id| !is_id)
            .count();
        let identity_lens_layers = n_layers.saturating_sub(active_lens_layers);
        let moe_layers = m.layers.iter().filter(|l| l.is_moe).count();
        let dense_layers = n_layers.saturating_sub(moe_layers);

        let (
            kv_mode,
            kv_quant,
            kv_hadamard,
            kv_bias_decouple,
            fp16_cap,
            fp16_used,
            q8_cap,
            q8_used,
            nf2_stored,
            nf2_max,
            compacted_lands,
            pool_stride,
        ) = if let Some(dkv) = &self.direct_kv {
            let fp_used = if dkv.fp16_sinks > 0 && dkv.fp16_pos.len() >= dkv.fp16_sinks {
                dkv.fp16_pos[..dkv.fp16_sinks]
                    .iter()
                    .filter(|&&p| p >= 0)
                    .count()
            } else {
                0
            };
            let q8_u = if dkv.q8_recent > 0 && dkv.q8_pos.len() >= dkv.q8_recent {
                dkv.q8_pos[..dkv.q8_recent]
                    .iter()
                    .filter(|&&p| p >= 0)
                    .count()
            } else {
                0
            };
            (
                "direct",
                dkv.quant.as_str(),
                dkv.hadamard,
                m.scoring != Scoring::Angular && !dkv.inv_freq.is_empty(),
                dkv.fp16_sinks,
                fp_used,
                dkv.q8_recent,
                q8_u,
                dkv.stored_len.first().copied().unwrap_or(0),
                dkv.max_slots,
                dkv.compacted_lands.first().copied().unwrap_or(0),
                dkv.pool_stride,
            )
        } else if let Some(ukv) = &self.ultra_kv {
            (
                "latent",
                ukv.quant.as_str(),
                ukv.hadamard,
                false,
                ukv.sink_tokens,
                (self.kv_len as usize).min(ukv.sink_tokens),
                ukv.recent_tokens,
                (self.kv_len as usize)
                    .saturating_sub(ukv.sink_tokens)
                    .min(ukv.recent_tokens),
                ukv.stored_len.first().copied().unwrap_or(0),
                ukv.max_slots,
                ukv.compacted_lands.first().copied().unwrap_or(0),
                ukv.pool_stride,
            )
        } else {
            let qname = if self.kv_f32 {
                "f32"
            } else if self.kv_i8 {
                "i8"
            } else {
                "f16"
            };
            (
                "paged",
                qname,
                false,
                false,
                0,
                0,
                self.ctx as usize,
                self.kv_len.max(0) as usize,
                self.kv_len.max(0) as usize,
                self.ctx as usize,
                0,
                1,
            )
        };

        let prefill_tps = if self.last_prefill_s > 1e-6 && self.last_prompt_tokens > 0 {
            self.last_prompt_tokens as f64 / self.last_prefill_s
        } else {
            0.0
        };
        let decode_tps = if self.last_decode_s > 1e-6 && self.last_generated_tokens > 0 {
            self.last_generated_tokens as f64 / self.last_decode_s
        } else {
            0.0
        };

        let mut out = String::with_capacity(n_layers * 512 + 1024);
        let arch_esc = crate::api::json::escape(m.arch.as_bytes());
        let _ = write!(
            out,
            "{{\"model\":{{\"arch\":\"{}\",\"scoring\":\"{}\",\"key_lens\":{},\"lens_gate\":{},\"n_layers\":{},\"active_lens_layers\":{},\"identity_lens_layers\":{},\"dense_layers\":{},\"moe_layers\":{},\"n_heads\":{},\"n_kv_heads\":{},\"gqa_group\":{},\"head_dim\":{},\"hidden\":{},\"vocab\":{},\"ffn\":{},\"moe_ffn\":{},\"n_experts\":{},\"moe_k\":{},\"rope_theta\":{:.1},\"temperature_max\":{:.2}}},",
            arch_esc,
            scoring,
            m.key_lens,
            m.lens_gate,
            n_layers,
            active_lens_layers,
            identity_lens_layers,
            dense_layers,
            moe_layers,
            n_heads,
            n_kv,
            gqa_group,
            m.head_dim,
            m.hidden,
            m.vocab,
            m.ffn,
            m.moe_ffn,
            m.n_experts,
            self.moe_k,
            m.rope_theta,
            m.temperature_max,
        );
        let _ = write!(
            out,
            "\"kv\":{{\"mode\":\"{}\",\"quant\":\"{}\",\"hadamard\":{},\"bias_decouple\":{},\"ctx_max\":{},\"kv_len\":{},\"kv_bytes\":{},\"fp16_sinks_cap\":{},\"fp16_sinks_used\":{},\"q8_recent_cap\":{},\"q8_recent_used\":{},\"nf2_stored_slots\":{},\"nf2_max_slots\":{},\"compacted_landmarks\":{},\"pool_stride\":{}}},",
            kv_mode,
            kv_quant,
            kv_hadamard,
            kv_bias_decouple,
            self.ctx,
            self.kv_len,
            self.kv_bytes(),
            fp16_cap,
            fp16_used,
            q8_cap,
            q8_used,
            nf2_stored,
            nf2_max,
            compacted_lands,
            pool_stride,
        );
        let _ = write!(
            out,
            "\"runtime\":{{\"forwards\":{},\"tokens_total\":{},\"last_prompt_tokens\":{},\"last_generated_tokens\":{},\"last_prefill_s\":{:.4},\"last_decode_s\":{:.4},\"prefill_tps\":{:.2},\"decode_tps\":{:.2},\"threads\":{},\"has_live_q_delta\":{}}},\"layers\":[",
            self.stat_forwards,
            self.stat_tokens,
            self.last_prompt_tokens,
            self.last_generated_tokens,
            self.last_prefill_s,
            self.last_decode_s,
            prefill_tps,
            decode_tps,
            self.threads(),
            self.lens_q_delta_valid,
        );

        for li in 0..n_layers {
            if li > 0 {
                out.push(',');
            }
            let base = li * n_heads;
            let active = !self.lens_is_identity.get(li).copied().unwrap_or(true);
            let is_moe = m.layers[li].is_moe;
            let mut gate_sum = 0.0f32;
            let mut gate_min = f32::INFINITY;
            let mut gate_max = f32::NEG_INFINITY;
            let mut dev_sum = 0.0f32;
            let mut qd_sum = 0.0f32;
            let mut attn_sq = 0.0f32;
            let mut t1_sum = 0.0f32;
            let mut t2_sum = 0.0f32;
            let mut t3_sum = 0.0f32;
            for h in 0..n_heads {
                let g = self.lens_head_gate.get(base + h).copied().unwrap_or(0.0);
                let dv = self.lens_head_dev.get(base + h).copied().unwrap_or(0.0);
                let qd = self.lens_head_q_delta.get(base + h).copied().unwrap_or(0.0);
                let an = self.lens_head_attn_norm.get(base + h).copied().unwrap_or(0.0);
                let tm = self
                    .lens_head_tier_mass
                    .get(base + h)
                    .copied()
                    .unwrap_or([0.0; 3]);
                gate_sum += g;
                if g < gate_min {
                    gate_min = g;
                }
                if g > gate_max {
                    gate_max = g;
                }
                dev_sum += dv;
                qd_sum += qd;
                attn_sq += an * an;
                t1_sum += tm[0];
                t2_sum += tm[1];
                t3_sum += tm[2];
            }
            let inv_h = if n_heads > 0 {
                1.0 / (n_heads as f32)
            } else {
                0.0
            };
            let gate_mean = gate_sum * inv_h;
            if !gate_min.is_finite() {
                gate_min = 0.0;
            }
            if !gate_max.is_finite() {
                gate_max = 0.0;
            }
            let matrix_dev = dev_sum * inv_h;
            let q_delta_pct = qd_sum * inv_h;
            let attn_norm = attn_sq.sqrt();
            let resid_norm = self.lens_layer_resid_norm.get(li).copied().unwrap_or(0.0);
            let sink_pct = t1_sum * inv_h * 100.0;
            let hot_pct = t2_sum * inv_h * 100.0;
            let nf2_pct = t3_sum * inv_h * 100.0;
            let off_diag_ratio = self.lens_layer_off_diag.get(li).copied().unwrap_or(0.0);

            let _ = write!(
                out,
                "{{\"layer\":{},\"is_moe\":{},\"active\":{},\"gate_mean\":{:.4},\"gate_min\":{:.4},\"gate_max\":{:.4},\"matrix_dev\":{:.4},\"off_diag_ratio\":{:.4},\"q_delta_pct\":{:.2},\"attn_norm\":{:.3},\"resid_norm\":{:.3},\"sink_pct\":{:.2},\"hot_pct\":{:.2},\"nf2_pct\":{:.2},\"moe_weights\":[",
                li,
                is_moe,
                active,
                gate_mean,
                gate_min,
                gate_max,
                matrix_dev,
                off_diag_ratio,
                q_delta_pct,
                attn_norm,
                resid_norm,
                sink_pct,
                hot_pct,
                nf2_pct,
            );
            let n_exp = m.n_experts as usize;
            if is_moe && n_exp > 0 {
                let mbase = li * n_exp;
                for ee in 0..n_exp {
                    if ee > 0 {
                        out.push(',');
                    }
                    let mw = self.lens_layer_moe_w.get(mbase + ee).copied().unwrap_or(0.0);
                    let _ = write!(out, "{:.4}", mw);
                }
            }
            out.push_str("],\"head_gates\":[");
            for h in 0..n_heads {
                if h > 0 {
                    out.push(',');
                }
                let g = self.lens_head_gate.get(base + h).copied().unwrap_or(0.0);
                let _ = write!(out, "{:.4}", g);
            }
            out.push_str("],\"head_devs\":[");
            for h in 0..n_heads {
                if h > 0 {
                    out.push(',');
                }
                let dv = self.lens_head_dev.get(base + h).copied().unwrap_or(0.0);
                let _ = write!(out, "{:.4}", dv);
            }
            out.push_str("],\"head_q_deltas\":[");
            for h in 0..n_heads {
                if h > 0 {
                    out.push(',');
                }
                let qd = self.lens_head_q_delta.get(base + h).copied().unwrap_or(0.0);
                let _ = write!(out, "{:.2}", qd);
            }
            out.push_str("],\"head_attn_norms\":[");
            for h in 0..n_heads {
                if h > 0 {
                    out.push(',');
                }
                let an = self.lens_head_attn_norm.get(base + h).copied().unwrap_or(0.0);
                let _ = write!(out, "{:.3}", an);
            }
            out.push_str("],\"head_sink_pcts\":[");
            for h in 0..n_heads {
                if h > 0 {
                    out.push(',');
                }
                let sp = self
                    .lens_head_tier_mass
                    .get(base + h)
                    .map(|t| t[0] * 100.0)
                    .unwrap_or(0.0);
                let _ = write!(out, "{:.1}", sp);
            }
            out.push_str("],\"head_hot_pcts\":[");
            for h in 0..n_heads {
                if h > 0 {
                    out.push(',');
                }
                let hp = self
                    .lens_head_tier_mass
                    .get(base + h)
                    .map(|t| t[1] * 100.0)
                    .unwrap_or(0.0);
                let _ = write!(out, "{:.1}", hp);
            }
            out.push_str("]}");
        }
        out.push_str("]}");
        out
    }
    pub fn stat_proposed(&self) -> u64 {
        self.stat_proposed
    }
    fn dump_prof(&self) {
        if !self.profile || self.prof.layers == 0 {
            return;
        }
        let tot = self.prof.qkv + self.prof.attn + self.prof.mlp + self.prof.moe + self.prof.lm;
        eprintln!(
            "[prof] layers={} qkv={:.3}s attn={:.3}s dense_mlp={:.3}s moe={:.3}s lm_head={:.3}s total={:.3}s",
            self.prof.layers,
            self.prof.qkv,
            self.prof.attn,
            self.prof.mlp,
            self.prof.moe,
            self.prof.lm,
            tot
        );
        eprintln!(
            "[prof-attn] q_prepare={:.3}s attn_dispatch={:.3}s kv_store={:.3}s o_proj={:.3}s",
            self.prof.attn_prep,
            self.prof.attn_disp,
            self.prof.attn_store,
            self.prof.attn - self.prof.attn_prep - self.prof.attn_disp - self.prof.attn_store
        );
        eprintln!(
            "[prof] share: qkv={:.0}% attn={:.0}% dense_mlp={:.0}% moe={:.0}% lm_head={:.0}%",
            100.0 * self.prof.qkv / tot,
            100.0 * self.prof.attn / tot,
            100.0 * self.prof.mlp / tot,
            100.0 * self.prof.moe / tot,
            100.0 * self.prof.lm / tot
        );
    }

    fn prefill_lane(&mut self, ids: &[i32], lane: u8, logits: &mut [f32]) -> NxResult<()> {
        let n = ids.len();
        if n == 0 {
            return Err(NxError::inval("empty prompt"));
        }
        if lane == 0 {
            return self.eval(ids, 0, logits);
        }
        let mut pos = vec![0i32; n];
        let lanes = vec![lane; n];
        for i in 0..n {
            pos[i] = i as i32;
        }
        let mut done = 0usize;
        let vocab = self.m.vocab as usize;
        let mut scratch = vec![0.0f32; vocab * 1];
        while done < n {
            let chunk = nx_min(n - done, self.max_batch as usize);
            let last = done + chunk == n;
            let dst: &mut [f32] = if last {
                logits
            } else {
                &mut scratch[..vocab]
            };
            let rc = unsafe {
                eval_batch(
                    self as *mut Engine,
                    &ids[done..done + chunk],
                    &pos[done..done + chunk],
                    &lanes[done..done + chunk],
                    dst,
                    false,
                )
            };
            if rc != NX_OK {
                return Err(NxError::new(rc, "prefill_lane"));
            }
            done += chunk;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_pair(
        &mut self,
        pa: &[i32],
        pb: &[i32],
        max_a: i32,
        max_b: i32,
        params_a: &SamplerParams,
        params_b: &SamplerParams,
        out_a: &mut [i32],
        out_b: &mut [i32],
        mut cb_a: Option<&mut dyn FnMut(i32) -> bool>,
        mut cb_b: Option<&mut dyn FnMut(i32) -> bool>,
    ) -> NxResult<(usize, usize)> {
        if self.n_lanes < 2 {
            return Err(NxError::inval(
                "generate_pair needs an engine created with lanes = 2",
            ));
        }
        if pa.is_empty() || pb.is_empty() || max_a <= 0 || max_b <= 0 {
            return Err(NxError::inval("generate_pair: bad args"));
        }
        if pa.len() as i32 + max_a > self.ctx || pb.len() as i32 + max_b > self.ctx {
            return Err(NxError::inval(format!(
                "generate_pair: context overflow (ctx {})",
                self.ctx
            )));
        }
        self.reset();
        if self.profile {
            self.prof = Prof {
                qkv: 0.0,
                attn: 0.0,
                attn_prep: 0.0,
                attn_disp: 0.0,
                attn_store: 0.0,
                mlp: 0.0,
                moe: 0.0,
                lm: 0.0,
                moe_route: 0.0,
                moe_gateup: 0.0,
                moe_down: 0.0,
                moe_axpy: 0.0,
                layers: 0,
            };
        }
        let vocab = self.m.vocab as usize;
        let mut logits_a = vec![0.0f32; vocab];
        let mut logits_b = vec![0.0f32; vocab];
        self.prefill_lane(pa, 0, &mut logits_a)?;
        self.prefill_lane(pb, 1, &mut logits_b)?;

        let mut rng: u64 = if params_a.seed != 0 {
            params_a.seed
        } else {
            0x9E37_79B9_7F4A_7C15
        };
        let mut hist_a: Vec<i32> = pa.to_vec();
        let mut hist_b: Vec<i32> = pb.to_vec();
        let mut sbuf = SampleBuf::new(vocab);
        let cap_a = nx_min(out_a.len(), max_a as usize);
        let cap_b = nx_min(out_b.len(), max_b as usize);
        let mut na = 0usize;
        let mut nb = 0usize;
        let mut cur_a = sample_buf(&logits_a[..vocab], params_a, &hist_a, &mut rng, &mut sbuf);
        let mut cur_b = sample_buf(&logits_b[..vocab], params_b, &hist_b, &mut rng, &mut sbuf);

        let mut run_a = true;
        let mut run_b = true;
        macro_rules! emit_a {
            ($t:expr) => {{
                if na < cap_a {
                    out_a[na] = $t;
                    na += 1;
                    hist_a.push($t);
                    if let Some(c) = cb_a.as_deref_mut() {
                        if c($t) {
                            run_a = false;
                        }
                    }
                } else {
                    run_a = false;
                }
                if $t == NX_TOKEN_IM_END || $t == NX_TOKEN_ENDOFTEXT {
                    run_a = false;
                }
            }};
        }
        macro_rules! emit_b {
            ($t:expr) => {{
                if nb < cap_b {
                    out_b[nb] = $t;
                    nb += 1;
                    hist_b.push($t);
                    if let Some(c) = cb_b.as_deref_mut() {
                        if c($t) {
                            run_b = false;
                        }
                    }
                } else {
                    run_b = false;
                }
                if $t == NX_TOKEN_IM_END || $t == NX_TOKEN_ENDOFTEXT {
                    run_b = false;
                }
            }};
        }
        emit_a!(cur_a);
        emit_b!(cur_b);

        let mut toks = [0i32; 2];
        let mut posv = [0i32; 2];
        let mut lanev = [0u8; 2];
        let mut lg = vec![0.0f32; 2 * vocab];
        while run_a || run_b {
            let mut n = 0usize;
            let mut row_a = usize::MAX;
            let mut row_b = usize::MAX;
            if run_a {
                toks[n] = cur_a;
                posv[n] = (pa.len() + na - 1) as i32;
                lanev[n] = 0;
                row_a = n;
                n += 1;
            }
            if run_b {
                toks[n] = cur_b;
                posv[n] = (pb.len() + nb - 1) as i32;
                lanev[n] = 1;
                row_b = n;
                n += 1;
            }
            if n == 0 {
                break;
            }
            let rc = unsafe {
                eval_batch(
                    self as *mut Engine,
                    &toks[..n],
                    &posv[..n],
                    &lanev[..n],
                    &mut lg[..n * vocab],
                    true,
                )
            };
            if rc != NX_OK {
                return Err(NxError::new(rc, "generate_pair eval"));
            }
            if row_a != usize::MAX {
                cur_a = sample_buf(
                    &lg[row_a * vocab..(row_a + 1) * vocab],
                    params_a,
                    &hist_a,
                    &mut rng,
                    &mut sbuf,
                );
            }
            if row_b != usize::MAX {
                cur_b = sample_buf(
                    &lg[row_b * vocab..(row_b + 1) * vocab],
                    params_b,
                    &hist_b,
                    &mut rng,
                    &mut sbuf,
                );
            }
            if run_a {
                emit_a!(cur_a);
            }
            if run_b {
                emit_b!(cur_b);
            }
        }
        self.last_generated_tokens = (na + nb) as i32;
        self.dump_prof();
        Ok((na, nb))
    }

    pub fn stat_accepted(&self) -> u64 {
        self.stat_accepted
    }
    pub fn pool_dispatches(&self) -> u64 {
        self.pool.as_ref().map(|p| p.dispatch_count()).unwrap_or(0)
    }

    pub fn eval(&mut self, tokens: &[i32], start_pos: i32, logits: &mut [f32]) -> NxResult<()> {
        let n_tokens = tokens.len() as i32;
        if n_tokens <= 0 {
            return Err(NxError::inval("empty eval"));
        }
        if start_pos < 0 || start_pos + n_tokens > self.ctx {
            return Err(NxError::inval(format!(
                "context overflow: requested {} tokens at position {}, limit {}",
                n_tokens, start_pos, self.ctx
            )));
        }
        let vocab = self.m.vocab as usize;
        let mut done = 0usize;
        while done < tokens.len() {
            let chunk = nx_min(tokens.len() - done, self.max_batch as usize);
            let last = done + chunk == tokens.len();
            let lp = if last {
                logits.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            let rc = unsafe {
                eval_chunk(
                    self as *mut Engine,
                    tokens[done..].as_ptr(),
                    chunk,
                    (start_pos + done as i32) as usize,
                    lp,
                    false,
                )
            };
            if rc != NX_OK {
                return Err(NxError::new(rc, "eval_chunk failed"));
            }
            done += chunk;
        }
        let _ = vocab;
        Ok(())
    }

    pub fn eval_multi(
        &mut self,
        tokens: &[i32],
        start_pos: i32,
        logits: &mut [f32],
    ) -> NxResult<()> {
        let n_tokens = tokens.len() as i32;
        if n_tokens <= 0 || logits.is_empty() {
            return Err(NxError::inval("empty eval_multi"));
        }
        if start_pos < 0 || start_pos + n_tokens > self.ctx {
            return Err(NxError::inval(format!(
                "context overflow: requested {} tokens at position {}, limit {}",
                n_tokens, start_pos, self.ctx
            )));
        }
        let vocab = self.m.vocab as usize;
        let mut done = 0usize;
        while done < tokens.len() {
            let chunk = nx_min(tokens.len() - done, self.max_batch as usize);
            let lp = logits[(done) * vocab..].as_mut_ptr();
            let rc = unsafe {
                eval_chunk(
                    self as *mut Engine,
                    tokens[done..].as_ptr(),
                    chunk,
                    (start_pos + done as i32) as usize,
                    lp,
                    true,
                )
            };
            if rc != NX_OK {
                return Err(NxError::new(rc, "eval_chunk failed"));
            }
            done += chunk;
        }
        Ok(())
    }

    fn can_truncate_cleanly(&self, keep_tokens: usize) -> bool {
        if keep_tokens == 0 {
            return true;
        }
        if keep_tokens > self.kv_len.max(0) as usize {
            return false;
        }
        if let Some(u) = &self.ultra_kv {
            return u.can_truncate_cleanly(keep_tokens);
        }
        if let Some(d) = &self.direct_kv {
            return d.can_truncate_cleanly(keep_tokens);
        }
        true
    }

    pub fn kv_truncate(&mut self, keep_tokens: i32) -> NxResult<()> {
        if keep_tokens < 0 || keep_tokens > self.kv_len {
            return Err(NxError::inval("kv_truncate out of range"));
        }
        if let Some(u) = self.ultra_kv.as_mut() {
            u.truncate(keep_tokens as usize);
            self.kv_len = keep_tokens;
            return Ok(());
        }
        if let Some(d) = self.direct_kv.as_mut() {
            d.truncate(keep_tokens as usize);
            self.kv_len = keep_tokens;
            return Ok(());
        }
        let n = self.m.n_layers as usize * self.n_pages;
        for i in 0..n {
            let page = self.k_pages[i];
            let page_idx = i % self.n_pages;
            if page == u32::MAX {
                continue;
            }
            if page_idx * NX_KV_PAGE >= keep_tokens as usize {
                self.k_pages[i] = u32::MAX;
                if self.free_count < self.free_cap {
                    self.free_pages[self.free_count] = page;
                    self.free_count += 1;
                }
                continue;
            }
        }
        self.kv_len = keep_tokens;
        Ok(())
    }

    pub fn generate(
        &mut self,
        prompt: &[i32],
        max_tokens: i32,
        params: &SamplerParams,
        out: &mut [i32],
        on_token: Option<&mut dyn FnMut(i32) -> bool>,
    ) -> NxResult<usize> {
        let n_prompt = prompt.len() as i32;
        if n_prompt <= 0 || max_tokens <= 0 {
            return Err(NxError::inval("generate: bad args"));
        }
        if n_prompt > self.ctx {
            return Err(NxError::inval(format!(
                "prompt has {} tokens, context limit is {}",
                n_prompt, self.ctx
            )));
        }
        let vocab = self.m.vocab as usize;
        let mut logits = vec![0.0f32; vocab];
        let mut rng = if params.seed != 0 {
            params.seed
        } else {
            0x9E3779B97F4A7C15
        };

        self.last_prefill_s = 0.0;
        self.last_decode_s = 0.0;
        self.last_prompt_tokens = 0;
        self.last_generated_tokens = 0;
        self.stat_forwards = 0;
        self.stat_tokens = 0;
        self.stat_proposed = 0;
        self.stat_accepted = 0;
        self.thermal.reset_stats();

        let mut common = 0usize;
        let limit = nx_min(nx_min(self.prefix_len, prompt.len()), self.kv_len.max(0) as usize);
        while common < limit && self.prefix_tokens[common] == prompt[common] {
            common += 1;
        }
        let mut exact_logits_hit = common == prompt.len() && self.prefix_logits_len == prompt.len();
        if common == prompt.len() && !exact_logits_hit {
            common = prompt.len().saturating_sub(1);
        }

        if common == 0 || !self.can_truncate_cleanly(common) {
            self.reset();
            common = 0;
            exact_logits_hit = false;
        } else {
            self.kv_truncate(common as i32)?;
        }

        let t0 = time_now();
        if exact_logits_hit {
            logits[..vocab].copy_from_slice(&self.prefix_logits[..vocab]);
        } else {
            let eval_start = common;
            let eval_slice = &prompt[eval_start..];
            let capture = self.direct_kv.is_some() && !eval_slice.is_empty();
            let (t_start, t_len) = if capture {
                let len = eval_slice.len().min(MAX_TRACE_TOKENS);
                let start = prompt.len() - len;
                let nl = self.m.n_layers as usize;
                let nh = self.m.n_heads as usize;
                self.trace_buf = vec![0.0f32; nl * nh * len * len];
                self.trace_start = start;
                self.trace_len = len;
                (start, len)
            } else {
                (0, 0)
            };
            let rc = self.eval(eval_slice, eval_start as i32, &mut logits);
            if capture {
                let elapsed_ms = (time_now() - t0) * 1000.0;
                let weights = std::mem::take(&mut self.trace_buf);
                self.trace_start = 0;
                self.trace_len = 0;
                if rc.is_ok() && t_len > 0 {
                    let tr = self.build_trace(
                        &prompt[t_start..t_start + t_len],
                        weights,
                        &logits,
                        elapsed_ms,
                    );
                    if let Some(ref sink) = self.trace_sink {
                        sink(&tr);
                    }
                    self.last_trace = Some(tr);
                }
            }
            rc?;
        }
        self.last_prefill_s = time_now() - t0;
        self.prefix_tokens[..prompt.len()].copy_from_slice(prompt);
        if !exact_logits_hit {
            self.prefix_logits[..vocab].copy_from_slice(&logits[..vocab]);
        }
        self.prefix_len = prompt.len();
        self.prefix_logits_len = prompt.len();
        self.last_prompt_tokens = n_prompt;

        let mut pos = n_prompt;
        let out_cap = out.len();
        let mut generated = 0usize;

        if self.lookahead > 0 {
            generated = unsafe {
                lookahead_generate(
                    self as *mut Engine,
                    &mut logits,
                    &mut rng,
                    params,
                    out,
                    on_token,
                )?
            };
        } else {
            let mut on_token = on_token;
            let mut sbuf = std::mem::replace(&mut self.sample_buf, SampleBuf::new(1));
            while generated < max_tokens as usize && generated < out_cap {
                let tok = sample_buf(&logits, params, &out[..generated], &mut rng, &mut sbuf);
                out[generated] = tok;
                generated += 1;
                if let Some(cb) = on_token.as_deref_mut() {
                    if cb(tok) {
                        break;
                    }
                }
                if tok == NX_TOKEN_IM_END || tok == NX_TOKEN_ENDOFTEXT {
                    break;
                }
                if generated >= max_tokens as usize || pos >= self.ctx {
                    break;
                }
                let d0 = time_now();
                self.eval(&[tok], pos, &mut logits)?;
                self.last_decode_s += time_now() - d0;
                pos += 1;
            }
            self.sample_buf = sbuf;
        }

        let kv_now = (self.kv_len.max(0) as usize).min(self.ctx as usize);
        let gen_in_kv = kv_now.saturating_sub(prompt.len()).min(generated);
        if gen_in_kv > 0 {
            self.prefix_tokens[prompt.len()..prompt.len() + gen_in_kv]
                .copy_from_slice(&out[..gen_in_kv]);
        }
        self.prefix_len = prompt.len() + gen_in_kv;

        self.last_generated_tokens = generated as i32;
        self.thermal.sample_now();
        if self.profile && self.prof.layers > 0 {
            let tot = self.prof.qkv + self.prof.attn + self.prof.mlp + self.prof.moe + self.prof.lm;
            eprintln!(
                "[prof] layers={} qkv={:.3}s attn={:.3}s dense_mlp={:.3}s moe={:.3}s lm_head={:.3}s total={:.3}s",
                self.prof.layers, self.prof.qkv, self.prof.attn, self.prof.mlp, self.prof.moe, self.prof.lm, tot
            );
            eprintln!(
                "[prof-attn] q_prepare={:.3}s attn_dispatch={:.3}s kv_store={:.3}s o_proj={:.3}s",
                self.prof.attn_prep,
                self.prof.attn_disp,
                self.prof.attn_store,
                self.prof.attn - self.prof.attn_prep - self.prof.attn_disp - self.prof.attn_store
            );
            eprintln!(
                "[prof] share: qkv={:.0}% attn={:.0}% dense_mlp={:.0}% moe={:.0}% lm_head={:.0}%",
                if tot > 0.0 {
                    100.0 * self.prof.qkv / tot
                } else {
                    0.0
                },
                if tot > 0.0 {
                    100.0 * self.prof.attn / tot
                } else {
                    0.0
                },
                if tot > 0.0 {
                    100.0 * self.prof.mlp / tot
                } else {
                    0.0
                },
                if tot > 0.0 {
                    100.0 * self.prof.moe / tot
                } else {
                    0.0
                },
                if tot > 0.0 {
                    100.0 * self.prof.lm / tot
                } else {
                    0.0
                },
            );
            eprintln!(
                "[prof-moe] route={:.3}s gateup={:.3}s down={:.3}s axpy={:.3}s",
                self.prof.moe_route, self.prof.moe_gateup, self.prof.moe_down, self.prof.moe_axpy
            );
            self.prof = Prof {
                qkv: 0.0,
                attn: 0.0,
                attn_prep: 0.0,
                attn_disp: 0.0,
                attn_store: 0.0,
                mlp: 0.0,
                moe: 0.0,
                lm: 0.0,
                moe_route: 0.0,
                moe_gateup: 0.0,
                moe_down: 0.0,
                moe_axpy: 0.0,
                layers: 0,
            };
        }
        Ok(generated)
    }
}

unsafe fn prepare_weights(e: *mut Engine) -> NxResult<()> {
    let m = &(*e).m;
    let n_layers = m.n_layers as usize;
    let hidden = m.hidden as usize;
    let qdim = m.n_heads as usize * m.head_dim as usize;
    let kvdim = m.n_kv_heads as usize * m.head_dim as usize;
    let lens_per_layer = m.n_heads as usize * m.head_dim as usize * m.head_dim as usize;
    let proto_per_layer = m.n_experts as usize * m.hidden as usize;

    (*e).w_norm1 = vec![0.0; n_layers * hidden];
    (*e).w_norm2 = vec![0.0; n_layers * hidden];
    (*e).w_final = vec![0.0; hidden];
    (*e).w_bq = vec![0.0; n_layers * qdim];
    (*e).w_bk = vec![0.0; n_layers * kvdim];
    (*e).w_bv = vec![0.0; n_layers * kvdim];
    (*e).w_bo = vec![0.0; n_layers * hidden];
    (*e).w_lens = vec![0.0; n_layers * lens_per_layer];
    (*e).w_lens_t = vec![0.0; n_layers * lens_per_layer];
    (*e).w_lgate = vec![0.0; n_layers * m.n_heads as usize];
    (*e).lens_is_identity = vec![false; n_layers];
    (*e).w_ltemp = vec![0.0; n_layers * m.n_heads as usize];
    (*e).lens_head_gate = vec![0.0; n_layers * m.n_heads as usize];
    (*e).lens_head_dev = vec![0.0; n_layers * m.n_heads as usize];
    (*e).lens_layer_off_diag = vec![0.0; n_layers];
    (*e).lens_head_q_delta = vec![0.0; n_layers * m.n_heads as usize];
    (*e).lens_head_attn_norm = vec![0.0; n_layers * m.n_heads as usize];
    (*e).lens_head_tier_mass = vec![[0.0; 3]; n_layers * m.n_heads as usize];
    (*e).lens_layer_resid_norm = vec![0.0; n_layers];
    (*e).lens_layer_moe_w = vec![0.0; n_layers * m.n_experts as usize];
    (*e).lens_q_delta_valid = false;
    (*e).w_proto = vec![0.0; n_layers * proto_per_layer];
    (*e).w_gain = vec![0.0; n_layers * m.n_experts as usize];
    (*e).w_route = vec![0.0; n_layers * m.n_experts as usize];
    (*e).w_pnorm = vec![0.0; n_layers * m.n_experts as usize];
    (*e).w_gexp = vec![1.0; n_layers * m.n_experts as usize];

    let np = alloc_f32_tensor(m.tensor(m.final_norm))?;
    (*e).w_final.copy_from_slice(&np[..hidden]);

    for li in 0..n_layers {
        let l = &m.layers[li];
        let np = alloc_f32_tensor(m.tensor(l.attn_norm))?;
        (*e).w_norm1[li * hidden..li * hidden + hidden].copy_from_slice(&np[..hidden]);
        let np = alloc_f32_tensor(m.tensor(l.post_norm))?;
        (*e).w_norm2[li * hidden..li * hidden + hidden].copy_from_slice(&np[..hidden]);
        let np = alloc_f32_tensor(m.tensor(l.bq))?;
        (*e).w_bq[li * qdim..li * qdim + qdim].copy_from_slice(&np[..qdim]);
        let np = alloc_f32_tensor(m.tensor(l.bk))?;
        (*e).w_bk[li * kvdim..li * kvdim + kvdim].copy_from_slice(&np[..kvdim]);
        let np = alloc_f32_tensor(m.tensor(l.bv))?;
        (*e).w_bv[li * kvdim..li * kvdim + kvdim].copy_from_slice(&np[..kvdim]);
        let np = alloc_f32_tensor(m.tensor(l.bo))?;
        (*e).w_bo[li * hidden..li * hidden + hidden].copy_from_slice(&np[..hidden]);

        if let Some(kl) = l.key_lens {
            let np = alloc_f32_tensor(m.tensor(kl))?;
            (*e).w_lens[li * lens_per_layer..li * lens_per_layer + lens_per_layer]
                .copy_from_slice(&np);
        } else {
            for h in 0..m.n_heads as usize {
                for d in 0..m.head_dim as usize * m.head_dim as usize {
                    (*e).w_lens
                        [li * lens_per_layer + h * m.head_dim as usize * m.head_dim as usize + d] =
                        if d / m.head_dim as usize == d % m.head_dim as usize {
                            1.0
                        } else {
                            0.0
                        };
                }
            }
        }
        if let Some(lg) = l.lens_gate {
            let np = alloc_f32_tensor(m.tensor(lg))?;
            (*e).w_lgate[li * m.n_heads as usize..li * m.n_heads as usize + m.n_heads as usize]
                .copy_from_slice(&np[..m.n_heads as usize]);
        }
        let mut layer_identity = true;
        let mut layer_off_sq = 0.0f64;
        let mut layer_tot_sq = 0.0f64;
        for h in 0..m.n_heads as usize {
            let src = li * lens_per_layer + h * m.head_dim as usize * m.head_dim as usize;
            let dst = li * lens_per_layer + h * m.head_dim as usize * m.head_dim as usize;
            let hd = m.head_dim as usize;
            let gate = if m.lens_gate {
                sigmoidf_local((*e).w_lgate[li * m.n_heads as usize + h])
            } else if l.key_lens.is_some() {
                1.0f32
            } else {
                0.0f32
            };
            let inv_gate = 1.0f32 - gate;
            let mut dev_sq = 0.0f64;
            for d in 0..hd {
                for j in 0..hd {
                    let diag = if d == j { 1.0f32 } else { 0.0f32 };
                    let folded = inv_gate * diag + gate * (*e).w_lens[src + j * hd + d];
                    (*e).w_lens_t[dst + d * hd + j] = folded;
                    let diff = folded - diag;
                    if diff.abs() > 1e-6 {
                        layer_identity = false;
                    }
                    dev_sq += (diff as f64) * (diff as f64);
                    let f64v = folded as f64;
                    layer_tot_sq += f64v * f64v;
                    if d != j {
                        layer_off_sq += f64v * f64v;
                    }
                }
            }
            (*e).lens_head_gate[li * m.n_heads as usize + h] = gate;
            (*e).lens_head_dev[li * m.n_heads as usize + h] =
                (dev_sq / (hd.max(1) as f64)).sqrt() as f32;
        }
        (*e).lens_is_identity[li] = layer_identity;
        (*e).lens_layer_off_diag[li] = (layer_off_sq / (layer_tot_sq + 1e-12)).sqrt() as f32;
        if let Some(lt) = l.log_temperature {
            let np = alloc_f32_tensor(m.tensor(lt))?;
            (*e).w_ltemp[li * m.n_heads as usize..li * m.n_heads as usize + m.n_heads as usize]
                .copy_from_slice(&np[..m.n_heads as usize]);
        }

        if l.is_moe {
            let np = alloc_f32_tensor(m.tensor(l.prototypes.unwrap()))?;
            (*e).w_proto[li * proto_per_layer..li * proto_per_layer + proto_per_layer]
                .copy_from_slice(&np);
            for h in 0..m.n_experts as usize {
                let pv = li * proto_per_layer + h * hidden;
                let mut pn = 0.0f32;
                for d in 0..hidden {
                    pn += (*e).w_proto[pv + d] * (*e).w_proto[pv + d];
                }
                pn = pn.sqrt();
                if pn < 1e-6 {
                    pn = 1e-6;
                }
                (*e).w_pnorm[li * m.n_experts as usize + h] = 1.0 / pn;
            }
            if let Some(eg) = l.expert_gain {
                let np = alloc_f32_tensor(m.tensor(eg))?;
                (*e).w_gain
                    [li * m.n_experts as usize..li * m.n_experts as usize + m.n_experts as usize]
                    .copy_from_slice(&np[..m.n_experts as usize]);
                for h in 0..m.n_experts as usize {
                    (*e).w_gexp[li * m.n_experts as usize + h] =
                        (*e).w_gain[li * m.n_experts as usize + h].exp();
                }
            }
            if let Some(rb) = l.route_bias {
                let np = alloc_f32_tensor(m.tensor(rb))?;
                (*e).w_route
                    [li * m.n_experts as usize..li * m.n_experts as usize + m.n_experts as usize]
                    .copy_from_slice(&np[..m.n_experts as usize]);
            }
        }
    }
    Ok(())
}

struct EvalWs {
    x: *mut f32,
    xn: *mut f32,
    attn: *mut f32,
    mlp_out: *mut f32,
    gather: *mut f32,
    q: *mut f32,
    knew: *mut f32,
    vnew: *mut f32,
    mgate: *mut f32,
    mup: *mut f32,
    mbuf: *mut f32,
    score: *mut f32,
    kn: *mut f32,
    qtmp: *mut f32,
    moe_idx: *mut i32,
    moe_w: *mut f32,
    sel_map: *mut i32,
    sel_w: *mut f32,
}

unsafe fn prepare_ws(e: *mut Engine) -> EvalWs {
    let m = &(*e).m;
    let h = m.hidden as usize;
    let qd = m.n_heads as usize * m.head_dim as usize;
    let kd = (*e).kv_dim;
    let ff = nx_max_i(m.ffn, if m.n_experts > 0 { m.moe_ffn } else { 0 }) as usize;
    let base = (*e).scratch.as_mut_ptr();
    let mb = (*e).max_batch as usize;
    let mut off = 0usize;
    let mut take = |n: usize| -> *mut f32 {
        let p = base.add(off);
        off += n;
        p
    };
    let x = take(mb * h);
    let xn = take(mb * h);
    let attn = take(mb * h);
    let mlp_out = take(mb * h);
    let gather = take((*e).route_cap * h);
    let q = take(mb * qd);
    let knew = take(mb * kd);
    let vnew = take(mb * kd);
    let mgate = take(mb * ff);
    let mup = take(mb * ff);
    let mbuf = take((*e).route_cap * h);
    let nthreads = (*e).pool.as_ref().map(|p| p.threads()).unwrap_or(1);
    let group = m.n_heads as usize / m.n_kv_heads as usize;
    let attn_ctx = if m.ultra_kv_active {
        0
    } else {
        (*e).ctx as usize
    };
    let tq = if attn_ctx > 0 {
        attn_tile(group, attn_ctx)
    } else {
        0
    };
    let score = take(nthreads * tq * group * attn_ctx);
    let kn = take(nthreads * attn_ctx);
    let qtmp = take(nthreads * tq * group * m.head_dim as usize);
    let moe_idx = take(mb * (*e).moe_k as usize) as *mut i32;
    let moe_w = take(mb * (*e).moe_k as usize);
    let sel_map = take((*e).route_cap) as *mut i32;
    let sel_w = take((*e).route_cap);
    EvalWs {
        x,
        xn,
        attn,
        mlp_out,
        gather,
        q,
        knew,
        vnew,
        mgate,
        mup,
        mbuf,
        score,
        kn,
        qtmp,
        moe_idx,
        moe_w,
        sel_map,
        sel_w,
    }
}

unsafe fn kv_store_lane(
    e: *mut Engine,
    lane: usize,
    layer: usize,
    pos: usize,
    k: *const f32,
    v: *const f32,
) {
    let lp = lane * (*e).lane_stride + layer * (*e).n_pages + (pos / NX_KV_PAGE);
    let mut page = (*e).k_pages[lp];
    if page == u32::MAX {
        if (*e).free_count > 0 {
            (*e).free_count -= 1;
            page = (*e).free_pages[(*e).free_count];
        } else {
            page = (*e).next_page;
            (*e).next_page += 1;
        }
        (*e).k_pages[lp] = page;
    }
    let slot = page as usize * NX_KV_PAGE + (pos % NX_KV_PAGE);
    let idx = slot * (*e).kv_dim;
    let kh = slot * (*e).m.n_kv_heads as usize;
    if (*e).kv_f32 {
        let kd = (*e).kv_dim;
        let kc = (*e).k_cache.as_u8_mut() as *mut f32;
        let vc = (*e).v_cache.as_u8_mut() as *mut f32;
        std::ptr::copy_nonoverlapping(k, kc.add(idx), kd);
        std::ptr::copy_nonoverlapping(v, vc.add(idx), kd);
    } else if (*e).kv_i8 {
        let kc = (*e).k_cache.as_u8_mut() as *mut u8;
        let vc = (*e).v_cache.as_u8_mut() as *mut u8;
        let dim = (*e).m.head_dim as usize;
        let n_kv = (*e).m.n_kv_heads as usize;
        for kvh in 0..n_kv {
            let kv = k.add(kvh * dim);
            let vv = v.add(kvh * dim);
            let kscale = kernels::quantize_i8(kv, kc.add(idx + kvh * dim), dim);
            let vscale = kernels::quantize_i8(vv, vc.add(idx + kvh * dim), dim);
            (*e).k_scale[kh + kvh] = kscale;
            (*e).v_scale[kh + kvh] = vscale;
        }
    } else {
        let kc = (*e).k_cache.as_u8_mut() as *mut u16;
        let vc = (*e).v_cache.as_u8_mut() as *mut u16;
        kernels::f32_to_f16_bulk(k, kc.add(idx), (*e).kv_dim);
        kernels::f32_to_f16_bulk(v, vc.add(idx), (*e).kv_dim);
    }
    if (*e).m.scoring == Scoring::Angular {
        let dim = (*e).m.head_dim as usize;
        for kvh in 0..(*e).m.n_kv_heads as usize {
            let kv = k.add(kvh * dim);
            let mut norm = kernels::dot_f32(kv, kv, dim);
            norm = norm.sqrt();
            if norm < 1e-6 {
                norm = 1e-6;
            }
            (*e).k_norm[kh + kvh] = 1.0 / norm;
        }
    }
}

struct QPrepArgs {
    e: *mut Engine,
    li: usize,
    n_tokens: usize,
    q: *mut f32,
    scratch: *mut f32,
}

unsafe fn q_prep_worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const QPrepArgs);
    let e = a.e;
    let m = &(*e).m;
    let dim = m.head_dim as usize;
    let n_heads = m.n_heads as usize;
    let hidden = m.hidden as usize;
    let use_angular = m.scoring == Scoring::Angular;
    let skip_lens = (*e).lens_is_identity[a.li];
    let w_lens_t = (*e).w_lens_t.as_ptr();

    let start = (n_heads * tid) / nthreads;
    let end = (n_heads * (tid + 1)) / nthreads;
    for h in start..end {
        let qh = a.q.add(h * dim);
        if use_angular {
            for t in 0..a.n_tokens {
                let v = qh.add(t * hidden);
                let qn = 1.0f32 / (kernels::dot_f32(v, v, dim) + 1e-6).sqrt();
                kernels::vec_scale(v, qn, dim);
            }
        }
        if skip_lens {
            continue;
        }
        let lt = a.li * n_heads * dim * dim + h * dim * dim;
        if a.n_tokens >= 4 {
            crate::core::ops::sgemm_f32(
                dim,
                a.n_tokens,
                dim,
                a.scratch.add(h * dim),
                hidden as isize,
                1,
                false,
                w_lens_t.add(lt),
                1,
                dim as isize,
                qh,
                hidden as isize,
                1,
            );
        } else {
            for d in 0..dim {
                let row = w_lens_t.add(lt + d * dim);
                let mut t = 0usize;
                while t < a.n_tokens {
                    *a.scratch.add(t * hidden + h * dim + d) =
                        kernels::dot_f32(qh.add(t * hidden), row, dim);
                    t += 1;
                }
            }
        }
        for t in 0..a.n_tokens {
            let v = qh.add(t * hidden);
            let s = a.scratch.add(t * hidden + h * dim);
            if t + 1 == a.n_tokens {
                let mut q_norm2 = 0.0f32;
                let mut diff2 = 0.0f32;
                for d in 0..dim {
                    let qb = *v.add(d);
                    let qa = *s.add(d);
                    let df = qa - qb;
                    q_norm2 += qb * qb;
                    diff2 += df * df;
                }
                let pct = (diff2.sqrt() / (q_norm2.sqrt() + 1e-6)) * 100.0;
                *(*e).lens_head_q_delta.as_mut_ptr().add(a.li * n_heads + h) = pct;
            }
            std::ptr::copy_nonoverlapping(s, v, dim);
        }
    }
}

unsafe fn q_prep_needed(e: *mut Engine) -> bool {
    let m = &(*e).m;
    (m.scoring == Scoring::LensDot || m.scoring == Scoring::Angular) && m.key_lens
        || m.scoring == Scoring::Angular
}

unsafe fn q_prepare(e: *mut Engine, li: usize, n_tokens: usize, q: *mut f32, scratch: *mut f32) {
    let m = &(*e).m;
    if m.scoring != Scoring::Angular && (*e).lens_is_identity[li] {
        return;
    }
    let args = QPrepArgs {
        e,
        li,
        n_tokens,
        q,
        scratch,
    };
    let ptr = &args as *const QPrepArgs as *const u8;
    let dim = m.head_dim as usize;
    let macs = m.n_heads as u64 * n_tokens as u64 * dim as u64 * dim as u64;
    match &(*e).pool {
        Some(p) if p.threads() > 1 && macs > ATTENTION_SPLIT_MIN_MACS => unsafe {
            p.parallel(q_prep_worker, ptr)
        }
        _ => q_prep_worker(ptr, 0, 1),
    }
}
struct AttnArgs {
    e: *mut Engine,
    li: usize,
    n_tokens: usize,
    start_pos: usize,
    q: *const f32,
    out: *mut f32,
    score: *mut f32,
    kn: *mut f32,
    qtmp: *mut f32,
    pos: *const i32,
    lane: *const u8,
    q_ready: bool,
    fuse: bool,
}

const ATTENTION_SPLIT_MIN_MACS: u64 = 1_500_000;

const ATTENTION_PREFETCH_KEYS: usize = 4;

const MAX_ATTN_TILE: usize = 8;

fn attn_tile(group: usize, ctx: usize) -> usize {
    static TILE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *TILE.get_or_init(|| {
        let want = match std::env::var("NEXUS_ATTN_TQ") {
            Ok(v) => v.trim().parse::<usize>().unwrap_or(4),
            Err(_) => 4,
        };
        let mut tq = want.clamp(1, MAX_ATTN_TILE);
        let per_query = group.max(1) * ctx.max(1);
        while tq > 1 && tq * per_query > (1 << 18) {
            tq -= 1;
        }
        tq
    })
}

fn tile_first_key(nkeys: usize, window: usize) -> usize {
    if window > 0 && nkeys > window {
        nkeys - window
    } else {
        0
    }
}

fn attn_fuse() -> bool {
    static FUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FUSE.get_or_init(|| match std::env::var("NEXUS_ATTN_FUSE") {
        Ok(v) => v.trim() != "0",
        Err(_) => true,
    })
}

unsafe fn qk_f16_group(k: *const u16, qtmp: *const f32, dim: usize, group: usize, out: *mut f32) {
    match group {
        1 => nsimd::dot_f16_group::<1>(k, qtmp, dim, out),
        2 => nsimd::dot_f16_group::<2>(k, qtmp, dim, out),
        3 => nsimd::dot_f16_group::<3>(k, qtmp, dim, out),
        4 => nsimd::dot_f16_group::<4>(k, qtmp, dim, out),
        5 => nsimd::dot_f16_group::<5>(k, qtmp, dim, out),
        6 => nsimd::dot_f16_group::<6>(k, qtmp, dim, out),
        7 => nsimd::dot_f16_group::<7>(k, qtmp, dim, out),
        8 => nsimd::dot_f16_group::<8>(k, qtmp, dim, out),
        _ => {
            for h in 0..group {
                *out.add(h) = kernels::dot_f16(k, qtmp.add(h * dim), dim);
            }
        }
    }
}

unsafe fn av_f16_group(v: *const u16, sc: *const f32, out: *mut f32, dim: usize, group: usize) {
    match group {
        1 => nsimd::axpy_f16_group::<1>(v, sc, out, dim),
        2 => nsimd::axpy_f16_group::<2>(v, sc, out, dim),
        3 => nsimd::axpy_f16_group::<3>(v, sc, out, dim),
        4 => nsimd::axpy_f16_group::<4>(v, sc, out, dim),
        5 => nsimd::axpy_f16_group::<5>(v, sc, out, dim),
        6 => nsimd::axpy_f16_group::<6>(v, sc, out, dim),
        7 => nsimd::axpy_f16_group::<7>(v, sc, out, dim),
        8 => nsimd::axpy_f16_group::<8>(v, sc, out, dim),
        _ => {
            for h in 0..group {
                kernels::axpy_f16(out.add(h * dim), v, *sc.add(h), dim);
            }
        }
    }
}

unsafe fn attention_worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const AttnArgs);
    let e = a.e;
    let m = &(*e).m;
    let li = a.li;
    let n_tokens = a.n_tokens;
    let _ = a.start_pos;
    let q = a.q;
    let out = a.out;
    let fuse = a.fuse;
    let pos_base = a.pos;
    let lane_base = a.lane;
    let lane_stride = (*e).lane_stride;
    let lanes = (*e).n_lanes;
    let dim = m.head_dim as usize;
    let n_heads = m.n_heads as usize;
    let n_kv = m.n_kv_heads as usize;
    let group = n_heads / n_kv;
    let scale = 1.0f32 / (dim as f32).sqrt();
    let window = (*e).window;
    let n_pages = (*e).n_pages;
    let ctx = (*e).ctx as usize;

    let kv_f32 = (*e).kv_f32;
    let kv_i8 = (*e).kv_i8;
    let kc_f32 = if kv_f32 {
        (*e).k_cache.as_u8() as *const f32
    } else {
        std::ptr::null()
    };
    let kc_f16 = if !kv_f32 && !kv_i8 {
        (*e).k_cache.as_u8() as *const u16
    } else {
        std::ptr::null()
    };
    let kc_i8 = if kv_i8 {
        (*e).k_cache.as_u8()
    } else {
        std::ptr::null()
    };
    let vc_f32 = if kv_f32 {
        (*e).v_cache.as_u8() as *const f32
    } else {
        std::ptr::null()
    };
    let vc_f16 = if !kv_f32 && !kv_i8 {
        (*e).v_cache.as_u8() as *const u16
    } else {
        std::ptr::null()
    };
    let vc_i8 = if kv_i8 {
        (*e).v_cache.as_u8()
    } else {
        std::ptr::null()
    };
    let k_scale = if kv_i8 {
        (*e).k_scale.as_ptr()
    } else {
        std::ptr::null()
    };
    let v_scale = if kv_i8 {
        (*e).v_scale.as_ptr()
    } else {
        std::ptr::null()
    };
    let recency_rate = (*e).recency_rate;
    let use_angular = m.scoring == Scoring::Angular;
    let use_lens = (m.scoring == Scoring::LensDot || m.scoring == Scoring::Angular) && m.key_lens;
    let _w_lgate = (*e).w_lgate.as_ptr();
    let w_ltemp = (*e).w_ltemp.as_ptr();
    let w_lens_t = (*e).w_lens_t.as_ptr();
    let k_norm = (*e).k_norm.as_ptr();

    let tq_max = attn_tile(group, ctx);
    let fair = (n_tokens * n_kv) / nthreads.max(1);
    let tq = if lanes > 1 {
        1
    } else if fair >= tq_max {
        tq_max
    } else {
        fair.max(1)
    };
    let score_base = a.score.add(tid * tq_max * group * ctx);
    let kn_base = a.kn.add(tid * ctx);

    let tiles = (n_tokens + tq - 1) / tq;
    let tasks = tiles * n_kv;
    let start = (tasks * tid) / nthreads;
    let end = (tasks * (tid + 1)) / nthreads;

    let qtmp_base = a.qtmp.add(tid * tq_max * group * dim);
    let mut temp_buf = [[0.0f32; 8]; MAX_ATTN_TILE];
    let mut kv_buf = [0.0f32; 512];
    let mut qk_buf = [0.0f32; 8];
    let mut sc_buf = [0.0f32; 8];

    for task in start..end {
        let tile = task / n_kv;
        let kvh = task % n_kv;
        let t0 = tile * tq;
        let tn = if t0 + tq <= n_tokens { tq } else { n_tokens - t0 };
        let h_start = kvh * group;

        let pos_first = *pos_base.add(t0);
        let pos_last = *pos_base.add(t0 + tn - 1);
        let k_lo = tile_first_key(pos_first as usize + 1, window as usize);
        let k_hi = pos_last as usize + 1;

        let lstride = (*lane_base.add(t0) as usize) * lane_stride;

        if use_angular {
            for s in k_lo..k_hi {
                let lp = lstride + li * n_pages + (s / NX_KV_PAGE);
                let page = (*e).k_pages[lp];
                let slot = page as usize * NX_KV_PAGE + (s % NX_KV_PAGE);
                *kn_base.add(s) = *k_norm.add(slot * n_kv + kvh);
            }
        }

        for i in 0..tn {
            let t = t0 + i;
            for gh in 0..group {
                let h = h_start + gh;
                let qv = q.add(t * n_heads * dim + h * dim);
                let qtmp = qtmp_base.add((i * group + gh) * dim);
                std::ptr::copy_nonoverlapping(qv, qtmp, dim);

                if use_angular && !a.q_ready {
                    let mut qn = 0.0f32;
                    for d in 0..dim {
                        let v = *qtmp.add(d);
                        qn += v * v;
                    }
                    qn = 1.0f32 / (qn + 1e-6).sqrt();
                    for d in 0..dim {
                        *qtmp.add(d) *= qn;
                    }
                }

                if use_lens && !a.q_ready && !(*e).lens_is_identity[li] {
                    let lens_t = li * n_heads * dim * dim + h * dim * dim;
                    let mut ql = [0.0f32; 512];
                    for d in 0..dim {
                        let row = w_lens_t.add(lens_t + d * dim);
                        ql[d] = kernels::dot_f32(qtmp, row, dim);
                    }
                    if t + 1 == n_tokens {
                        let mut q_norm2 = 0.0f32;
                        let mut diff2 = 0.0f32;
                        for d in 0..dim {
                            let qb = *qtmp.add(d);
                            let qa = ql[d];
                            let df = qa - qb;
                            q_norm2 += qb * qb;
                            diff2 += df * df;
                        }
                        let pct = (diff2.sqrt() / (q_norm2.sqrt() + 1e-6)) * 100.0;
                        *(*e).lens_head_q_delta.as_mut_ptr().add(li * n_heads + h) = pct;
                    }
                    std::ptr::copy_nonoverlapping(ql.as_ptr(), qtmp, dim);
                }

                temp_buf[i][gh] = if use_angular {
                    let t_val = (*w_ltemp.add(li * n_heads + h)).exp();
                    if t_val > m.temperature_max {
                        m.temperature_max
                    } else {
                        t_val
                    }
                } else {
                    1.0f32
                };
            }
        }

        for s in k_lo..k_hi {
            if s + ATTENTION_PREFETCH_KEYS < k_hi {
                let sp = s + ATTENTION_PREFETCH_KEYS;
                let lpp = lstride + li * n_pages + (sp / NX_KV_PAGE);
                let pagep = (*e).k_pages[lpp];
                let slotp = pagep as usize * NX_KV_PAGE + (sp % NX_KV_PAGE);
                if kv_f32 {
                    nsimd::prefetch(kc_f32.add(slotp * (*e).kv_dim + kvh * dim) as *const u8);
                } else if !kv_i8 {
                    nsimd::prefetch(kc_f16.add(slotp * (*e).kv_dim + kvh * dim) as *const u8);
                    nsimd::prefetch(kc_f16.add(slotp * (*e).kv_dim + kvh * dim + 64) as *const u8);
                }
            }
            let lp = lstride + li * n_pages + (s / NX_KV_PAGE);
            let page = (*e).k_pages[lp];
            let slot = page as usize * NX_KV_PAGE + (s % NX_KV_PAGE);
            let kbase = slot * (*e).kv_dim + kvh * dim;
            let kh = slot * n_kv;

            let direct_i8 = kv_i8 && fuse && group <= 8;
            let direct_f32 = kv_f32 && fuse && group <= 8;
            let kptr: *const f32 = if kv_f32 {
                kc_f32.add(kbase)
            } else if kv_i8 && !direct_i8 {
                let sc = *k_scale.add(kh + kvh);
                kernels::convert_i8_scaled(kc_i8.add(kbase), sc, kv_buf.as_mut_ptr(), dim);
                kv_buf.as_ptr()
            } else {
                std::ptr::null()
            };

            let kn_val = *kn_base.add(s);
            let i_first = if s > pos_first as usize {
                s - pos_first as usize
            } else {
                0
            };
            for i in i_first..tn {
                let pos = *pos_base.add(t0 + i);
                let nkeys = pos as usize + 1;
                let fk = tile_first_key(nkeys, window as usize);
                if s < fk {
                    continue;
                }
                let si = s - fk;
                let qp = qtmp_base.add(i * group * dim);
                if !kv_f32 && !kv_i8 && fuse {
                    qk_f16_group(kc_f16.add(kbase), qp, dim, group, qk_buf.as_mut_ptr());
                } else if !kv_f32 && !kv_i8 {
                    for gh in 0..group {
                        qk_buf[gh] = kernels::dot_f16(kc_f16.add(kbase), qp.add(gh * dim), dim);
                    }
                } else if direct_i8 {
                    let sc = *k_scale.add(kh + kvh);
                    nsimd::dot_i8_group_dyn(
                        kc_i8.add(kbase) as *const i8,
                        sc,
                        qp,
                        dim,
                        qk_buf.as_mut_ptr(),
                        group,
                    );
                } else if direct_f32 {
                    nsimd::dot_f32_group_dyn(kptr, qp, dim, qk_buf.as_mut_ptr(), group);
                } else {
                    for gh in 0..group {
                        qk_buf[gh] = kernels::dot_f32(kptr, qp.add(gh * dim), dim);
                    }
                }
                let rec = if recency_rate > 0.0 {
                    recency_rate * ((pos as i64 - s as i64) as f32 + 1.0).ln()
                } else {
                    0.0
                };
                let tb = &temp_buf[i];
                for gh in 0..group {
                    let qk = qk_buf[gh];
                    let mut sc = if use_angular {
                        qk * kn_val * tb[gh]
                    } else {
                        qk * scale
                    };
                    if recency_rate > 0.0 {
                        sc -= rec;
                    }
                    *score_base.add((i * group + gh) * ctx + si) = sc;
                }
            }
        }

        for i in 0..tn {
            let nkeys = *pos_base.add(t0 + i) as usize + 1;
            let fk = tile_first_key(nkeys, window as usize);
            for gh in 0..group {
                kernels::softmax(score_base.add((i * group + gh) * ctx), nkeys - fk);
            }
        }

        for i in 0..tn {
            let t = t0 + i;
            for gh in 0..group {
                let h = h_start + gh;
                std::ptr::write_bytes(out.add(t * m.hidden as usize + h * dim), 0, dim);
            }
        }
        if k_lo < k_hi && fuse && group <= 8 {
            let kv_dim = (*e).kv_dim;
            let p_lo = k_lo / NX_KV_PAGE;
            let p_hi = (k_hi - 1) / NX_KV_PAGE + 1;
            for p in p_lo..p_hi {
                let page = (*e).k_pages[lstride + li * n_pages + p] as usize;
                let page_k_lo = (p * NX_KV_PAGE).max(k_lo);
                let page_k_hi = ((p + 1) * NX_KV_PAGE).min(k_hi);
                if p + 1 < p_hi {
                    let next_page = (*e).k_pages[lstride + li * n_pages + p + 1] as usize;
                    let vp = (next_page * NX_KV_PAGE) * kv_dim + kvh * dim;
                    if kv_f32 {
                        nsimd::prefetch(vc_f32.add(vp) as *const u8);
                    } else if kv_i8 {
                        nsimd::prefetch(vc_i8.add(vp));
                    } else {
                        nsimd::prefetch(vc_f16.add(vp) as *const u8);
                    }
                }
                let i_first = if page_k_lo > pos_first as usize {
                    page_k_lo - pos_first as usize
                } else {
                    0
                };
                for i in i_first..tn {
                    let pos = *pos_base.add(t0 + i);
                    let nkeys = pos as usize + 1;
                    let fk = tile_first_key(nkeys, window as usize);
                    let q_lo = page_k_lo.max(fk);
                    let q_hi = page_k_hi.min(nkeys);
                    if q_lo >= q_hi {
                        continue;
                    }
                    let n_k = q_hi - q_lo;
                    let slot0 = page * NX_KV_PAGE + (q_lo - p * NX_KV_PAGE);
                    let vbase0 = slot0 * kv_dim + kvh * dim;
                    let sc0 = score_base.add((i * group) * ctx + (q_lo - fk));
                    let out_ptr = out.add((t0 + i) * m.hidden as usize + h_start * dim);
                    if kv_f32 {
                        nsimd::axpy_f32_group_block(
                            vc_f32.add(vbase0),
                            kv_dim,
                            sc0,
                            ctx,
                            n_k,
                            out_ptr,
                            dim,
                            group,
                        );
                    } else if kv_i8 {
                        nsimd::axpy_i8_group_block(
                            vc_i8.add(vbase0) as *const i8,
                            kv_dim,
                            v_scale.add(slot0 * n_kv + kvh),
                            n_kv,
                            sc0,
                            ctx,
                            n_k,
                            out_ptr,
                            dim,
                            group,
                        );
                    } else {
                        nsimd::axpy_f16_group_block(
                            vc_f16.add(vbase0),
                            kv_dim,
                            sc0,
                            ctx,
                            n_k,
                            out_ptr,
                            dim,
                            group,
                        );
                    }
                }
            }
        } else {
            for s in k_lo..k_hi {
                if s + ATTENTION_PREFETCH_KEYS < k_hi {
                    let sp = s + ATTENTION_PREFETCH_KEYS;
                    let lpp = lstride + li * n_pages + (sp / NX_KV_PAGE);
                    let pagep = (*e).k_pages[lpp];
                    let slotp = pagep as usize * NX_KV_PAGE + (sp % NX_KV_PAGE);
                    let vp = slotp * (*e).kv_dim + kvh * dim;
                    if kv_f32 {
                        nsimd::prefetch(vc_f32.add(vp) as *const u8);
                    } else if !kv_i8 {
                        nsimd::prefetch(vc_f16.add(vp) as *const u8);
                        nsimd::prefetch(vc_f16.add(vp + 64) as *const u8);
                    }
                }
                let lp = lstride + li * n_pages + (s / NX_KV_PAGE);
                let page = (*e).k_pages[lp];
                let slot = page as usize * NX_KV_PAGE + (s % NX_KV_PAGE);
                let vbase = slot * (*e).kv_dim + kvh * dim;
                let kh = slot * n_kv;

                let vptr: *const f32 = if kv_f32 {
                    vc_f32.add(vbase)
                } else if kv_i8 {
                    let sc = *v_scale.add(kh + kvh);
                    kernels::convert_i8_scaled(vc_i8.add(vbase), sc, kv_buf.as_mut_ptr(), dim);
                    kv_buf.as_ptr()
                } else {
                    std::ptr::null()
                };

                let i_first = if s > pos_first as usize {
                    s - pos_first as usize
                } else {
                    0
                };
                for i in i_first..tn {
                    let pos = *pos_base.add(t0 + i);
                    let nkeys = pos as usize + 1;
                    let fk = tile_first_key(nkeys, window as usize);
                    if s < fk {
                        continue;
                    }
                    let si = s - fk;
                    let t = t0 + i;
                    if !kv_f32 && !kv_i8 && fuse {
                        for gh in 0..group {
                            sc_buf[gh] = *score_base.add((i * group + gh) * ctx + si);
                        }
                        av_f16_group(
                            vc_f16.add(vbase),
                            sc_buf.as_ptr(),
                            out.add(t * m.hidden as usize + h_start * dim),
                            dim,
                            group,
                        );
                    } else if !kv_f32 && !kv_i8 {
                        for gh in 0..group {
                            let h = h_start + gh;
                            let out_ptr = out.add(t * m.hidden as usize + h * dim);
                            let sc = *score_base.add((i * group + gh) * ctx + si);
                            kernels::axpy_f16(out_ptr, vc_f16.add(vbase), sc, dim);
                        }
                    } else {
                        for gh in 0..group {
                            let h = h_start + gh;
                            let out_ptr = out.add(t * m.hidden as usize + h * dim);
                            let sc = *score_base.add((i * group + gh) * ctx + si);
                            kernels::axpy_f32(out_ptr, vptr, sc, dim);
                        }
                    }
                }
            }
        }
    }
}

unsafe fn attention_layer(
    e: *mut Engine,
    li: usize,
    n_tokens: usize,
    pos: *const i32,
    lane: *const u8,
    q: *const f32,
    out: *mut f32,
    w: &EvalWs,
    q_ready: bool,
) {
    let start_pos = *pos as usize;
    let args = AttnArgs {
        e,
        li,
        n_tokens,
        start_pos,
        pos,
        lane,
        q,
        out,
        score: w.score,
        kn: w.kn,
        qtmp: w.qtmp,
        q_ready,
        fuse: attn_fuse(),
    };
    let ptr = &args as *const AttnArgs as *const u8;

    let m = &(*e).m;
    let dim = m.head_dim as usize;
    let n_heads = m.n_heads as usize;
    let nkeys = *pos.add(n_tokens - 1) as usize + 1;
    let macs_per_head = n_tokens * (2 * nkeys * dim + dim * dim);
    let worth_splitting = n_heads as u64 * macs_per_head as u64 > ATTENTION_SPLIT_MIN_MACS;

    match &(*e).pool {
        Some(p) if p.threads() > 1 && worth_splitting => unsafe { p.parallel(attention_worker, ptr) },
        _ => attention_worker(ptr, 0, 1),
    }
}

unsafe fn moe_route(e: *mut Engine, li: usize, xh: *const f32, n_tokens: usize, w: &EvalWs) {
    let m = &(*e).m;
    let n_experts = m.n_experts as usize;
    let mk = (*e).moe_k as usize;
    let route_base = li * n_experts;
    let proto_base = li * n_experts * m.hidden as usize;
    let mut logit = [0.0f32; NX_MAX_EXPERTS];
    for t in 0..n_tokens {
        let x = xh.add(t * m.hidden as usize);
        let mut norm = kernels::dot_f32(x, x, m.hidden as usize);
        norm = norm.sqrt();
        if norm < 1e-6 {
            norm = 1e-6;
        }
        norm = 1.0 / norm;
        let w_proto = (*e).w_proto.as_ptr();
        let w_pnorm = (*e).w_pnorm.as_ptr();
        let w_gexp = (*e).w_gexp.as_ptr();
        for ee in 0..n_experts {
            let pv = w_proto.add(proto_base + ee * m.hidden as usize);
            let pn_inv = *w_pnorm.add(route_base + ee);
            let s = kernels::dot_f32(x, pv, m.hidden as usize) * norm;
            logit[ee] = s * pn_inv * *w_gexp.add(route_base + ee);
        }

        let w_route = (*e).w_route.as_ptr();
        let moe_idx = w.moe_idx.add(t * mk);
        let mut top_idx = [0i32; NX_MAX_EXPERTS];
        let mut top_val = [0.0f32; NX_MAX_EXPERTS];
        let mut n_top = 0usize;
        for ee in 0..n_experts {
            let v = logit[ee] + *w_route.add(route_base + ee);
            if n_top < mk {
                let mut pos = n_top;
                while pos > 0 && top_val[pos - 1] < v {
                    top_val[pos] = top_val[pos - 1];
                    top_idx[pos] = top_idx[pos - 1];
                    pos -= 1;
                }
                top_val[pos] = v;
                top_idx[pos] = ee as i32;
                n_top += 1;
            } else if v > top_val[mk - 1] {
                let mut pos = mk - 1;
                while pos > 0 && top_val[pos - 1] < v {
                    top_val[pos] = top_val[pos - 1];
                    top_idx[pos] = top_idx[pos - 1];
                    pos -= 1;
                }
                top_val[pos] = v;
                top_idx[pos] = ee as i32;
            }
        }
        for k in 0..mk {
            *moe_idx.add(k) = top_idx[k];
        }

        let i0 = top_idx[0] as usize;
        let mut mx = logit[i0];
        for k in 1..mk {
            let v = logit[top_idx[k] as usize];
            if v > mx {
                mx = v;
            }
        }
        let mut gsum = 0.0f32;
        for k in 0..mk {
            let v = (logit[top_idx[k] as usize] - mx).exp();
            *w.moe_w.add(t * mk + k) = v;
            gsum += v;
        }
        if gsum < 1e-9 {
            gsum = 1e-9;
        }
        let inv = 1.0 / gsum;
        for k in 0..mk {
            *w.moe_w.add(t * mk + k) *= inv;
        }
        let min_w = (*e).moe_min_weight;
        if min_w > 0.0 && mk > 1 {
            let mut keep_sum = *w.moe_w.add(t * mk);
            let mut pruned = false;
            for k in 1..mk {
                let wt = *w.moe_w.add(t * mk + k);
                if wt < min_w {
                    *moe_idx.add(k) = -1;
                    *w.moe_w.add(t * mk + k) = 0.0;
                    pruned = true;
                } else {
                    keep_sum += wt;
                }
            }
            if pruned && keep_sum > 1e-9 {
                let r = 1.0 / keep_sum;
                for k in 0..mk {
                    if *moe_idx.add(k) >= 0 {
                        *w.moe_w.add(t * mk + k) *= r;
                    }
                }
            }
        }
        if t + 1 == n_tokens && n_experts > 0 {
            let mbase = li * n_experts;
            for ee in 0..n_experts {
                (*e).lens_layer_moe_w[mbase + ee] = 0.0;
            }
            for k in 0..mk {
                let idx = *moe_idx.add(k);
                if idx >= 0 && (idx as usize) < n_experts {
                    (*e).lens_layer_moe_w[mbase + idx as usize] = *w.moe_w.add(t * mk + k);
                }
            }
        }
    }
}

unsafe fn moe_weight_for(e: *mut Engine, t: usize, expert: i32, w: &EvalWs) -> f32 {
    let mk = (*e).moe_k as usize;
    for k in 0..mk {
        if *w.moe_idx.add(t * mk + k) == expert {
            return *w.moe_w.add(t * mk + k);
        }
    }
    0.0
}

unsafe fn eval_chunk(
    e: *mut Engine,
    tokens: *const i32,
    n_tokens: usize,
    start_pos: usize,
    logits: *mut f32,
    all_logits: bool,
) -> i32 {
    if (*e).pos_buf.len() < n_tokens {
        (*e).pos_buf.resize(n_tokens, 0);
        (*e).lane_buf.resize(n_tokens, 0);
    }
    for t in 0..n_tokens {
        (*e).pos_buf[t] = (start_pos + t) as i32;
        (*e).lane_buf[t] = 0;
    }
    let pos = (*e).pos_buf.as_ptr();
    let lane = (*e).lane_buf.as_ptr();
    eval_chunk_core(e, tokens, n_tokens, start_pos, pos, lane, logits, all_logits)
}

pub unsafe fn eval_batch(
    e: *mut Engine,
    tokens: &[i32],
    pos: &[i32],
    lane: &[u8],
    logits: &mut [f32],
    all_logits: bool,
) -> i32 {
    let n = tokens.len();
    if pos.len() != n || lane.len() != n || n == 0 {
        return NX_ERR_INVAL;
    }
    if (*e).pos_buf.len() < n {
        (*e).pos_buf.resize(n, 0);
        (*e).lane_buf.resize(n, 0);
    }
    (*e).pos_buf[..n].copy_from_slice(pos);
    (*e).lane_buf[..n].copy_from_slice(lane);
    let p = (*e).pos_buf.as_ptr();
    let l = (*e).lane_buf.as_ptr();
    eval_chunk_core(
        e,
        tokens.as_ptr(),
        n,
        pos[0] as usize,
        p,
        l,
        logits.as_mut_ptr(),
        all_logits,
    )
}

unsafe fn eval_chunk_core(
    e: *mut Engine,
    tokens: *const i32,
    n_tokens: usize,
    start_pos: usize,
    pos: *const i32,
    lane: *const u8,
    logits: *mut f32,
    all_logits: bool,
) -> i32 {
    let m = &(*e).m;
    if n_tokens == 0 || start_pos as i32 + n_tokens as i32 > (*e).ctx {
        return NX_ERR_INVAL;
    }
    if n_tokens > (*e).max_batch as usize {
        return NX_ERR_INVAL;
    }
    let w = prepare_ws(e);
    let hidden = m.hidden as usize;
    let row_bytes = tensor_row_size(m.tensor(m.embed));
    for t in 0..n_tokens {
        let id = *tokens.add(t);
        if id < 0 || id as i32 >= m.vocab {
            return NX_ERR_INVAL;
        }
        let row = m.tensor(m.embed).data.add(id as usize * row_bytes);
        dequantize_row(m.tensor(m.embed).type_, row, w.x.add(t * hidden), hidden);
    }
    let rope_half = m.head_dim as usize / 2;
    let inv_freq = &(*e).rope_inv_freq;
    for t in 0..n_tokens {
        crate::core::ops::rope_precompute_cached(
            (*e).rope_cos.as_mut_ptr().add(t * rope_half),
            (*e).rope_sin.as_mut_ptr().add(t * rope_half),
            inv_freq,
            *pos.add(t) as usize,
        );
    }

    let qdim = m.n_heads as usize * m.head_dim as usize;
    let pool = &(*e).pool;
    let n_layers = m.n_layers as usize;
    let no_batch = (*e).no_batch;
    let profile = (*e).profile;

    #[cfg(feature = "candle")]
    let _candle: *mut () = match (*e).candle.as_mut() {
        Some(c) => (c as *mut crate::core::candle_ops::Candle) as *mut (),
        None => std::ptr::null_mut(),
    };
    #[cfg(not(feature = "candle"))]
    let _candle: *mut () = std::ptr::null_mut();

    let ggml_ptr: *mut crate::core::ggml_ops::GgmlBackend = match (*e).ggml.as_mut() {
        Some(g) => g as *mut crate::core::ggml_ops::GgmlBackend,
        None => std::ptr::null_mut(),
    };

    for li in 0..n_layers {
        let l = &m.layers[li];
        let n1 = (*e).w_norm1.as_ptr().add(li * hidden);
        let n2 = (*e).w_norm2.as_ptr().add(li * hidden);
        parallel_rmsnorm(w.xn, w.x, n1, n_tokens, hidden, m.eps, pool);
        let _p0 = if profile { time_now() } else { 0.0 };
        if (*e).ultra_kv.is_some() {
            let bq = (*e).w_bq.as_ptr().add(li * qdim);
            let ukv = (*e).ultra_kv.as_mut().unwrap();
            ukv.project_q_and_produce(m, li, w.xn, bq, w.q, n_tokens, pos, lane, pool);
            if profile {
                (*e).prof.qkv += time_now() - _p0;
            }
            let _pp = if profile { time_now() } else { 0.0 };
            if q_prep_needed(e) {
                q_prepare(e, li, n_tokens, w.q, w.attn);
            }
            if profile {
                (*e).prof.attn_prep += time_now() - _pp;
            }
            let _p0 = if profile { time_now() } else { 0.0 };
            for t in 0..n_tokens {
                let ct = (*e).rope_cos.as_ptr().add(t * rope_half);
                let st = (*e).rope_sin.as_ptr().add(t * rope_half);
                for qh in 0..m.n_heads as usize {
                    crate::core::ops::rope_apply(
                        w.q.add(t * qdim + qh * m.head_dim as usize),
                        m.head_dim as usize,
                        ct,
                        st,
                    );
                }
            }
            let _pd = if profile { time_now() } else { 0.0 };
            let ukv_mut = (*e).ultra_kv.as_mut().unwrap();
            ultra_kv_attend(
                ukv_mut,
                m,
                li,
                n_tokens,
                pos,
                lane,
                w.q,
                w.attn,
                (*e).rope_inv_freq.as_ptr(),
                (*e).window,
                (*e).recency_rate,
                pool,
            );
            if profile {
                (*e).prof.attn_disp += time_now() - _pd;
            }
            let hd = m.head_dim as usize;
            let n_heads = m.n_heads as usize;
            let last_attn = w.attn.add((n_tokens - 1) * qdim);
            for h in 0..n_heads {
                let hp = last_attn.add(h * hd);
                (*e).lens_head_attn_norm[li * n_heads + h] =
                    kernels::dot_f32(hp, hp, hd).sqrt();
            }
            let wo = *m.tensor(l.wo);
            let bo = (*e).w_bo.as_ptr().add(li * hidden);
            matmul_accumulate_bias(&wo, w.attn, bo, n_tokens, w.x, pool);
            if profile {
                (*e).prof.attn += time_now() - _p0;
            }
        } else {
            let ced_skip_kv = (*e).direct_kv.is_some()
                && m.ced_enabled
                && m.ced_encoder_layers > 0
                && li >= m.ced_encoder_layers;
            let wq = *m.tensor(l.wq);
            let bq = (*e).w_bq.as_ptr().add(li * qdim);
            if ced_skip_kv {
                let mut used = false;
                if !ggml_ptr.is_null() {
                    used = (*ggml_ptr).matmul_impl(
                        &wq,
                        w.xn,
                        wq.dims[0] as usize,
                        bq,
                        n_tokens,
                        w.q,
                        false,
                        pool,
                    );
                }
                if !used {
                    matmul_add_bias(&wq, w.xn, bq, n_tokens, w.q, pool);
                }
            } else {
                let wk = *m.tensor(l.wk);
                let wv = *m.tensor(l.wv);
                let bk = (*e).w_bk.as_ptr().add(li * (*e).kv_dim);
                let bv = (*e).w_bv.as_ptr().add(li * (*e).kv_dim);
                let qkv_jobs = [
                    MatmulJob { w: wq, x: w.xn, n_tokens, y: w.q, bias: bq },
                    MatmulJob { w: wk, x: w.xn, n_tokens, y: w.knew, bias: bk },
                    MatmulJob { w: wv, x: w.xn, n_tokens, y: w.vnew, bias: bv },
                ];
                #[allow(unused_mut)]
                let mut used = false;
                #[cfg(feature = "candle")]
                if !_candle.is_null() {
                    let cp = _candle as *mut crate::core::candle_ops::Candle;
                    if unsafe { (*cp).matmul_batch(&qkv_jobs) } {
                        used = true;
                    }
                }
                if !used && !ggml_ptr.is_null() {
                    used = (*ggml_ptr).matmul_batch_impl(&qkv_jobs, None, false, pool);
                }
                if !used {
                    if !no_batch {
                        matmul_batch(&qkv_jobs, pool);
                    } else {
                        matmul_add_bias(&wq, w.xn, bq, n_tokens, w.q, pool);
                        matmul_add_bias(&wk, w.xn, bk, n_tokens, w.knew, pool);
                        matmul_add_bias(&wv, w.xn, bv, n_tokens, w.vnew, pool);
                    }
                }
            }
            if profile {
                (*e).prof.qkv += time_now() - _p0;
            }

            let q_ready = q_prep_needed(e);
            let _pp = if profile { time_now() } else { 0.0 };
            if q_ready {
                q_prepare(e, li, n_tokens, w.q, w.attn);
            }
            if profile {
                (*e).prof.attn_prep += time_now() - _pp;
            }

            for t in 0..n_tokens {
                let ct = (*e).rope_cos.as_ptr().add(t * rope_half);
                let st = (*e).rope_sin.as_ptr().add(t * rope_half);
                for qh in 0..m.n_heads as usize {
                    crate::core::ops::rope_apply(
                        w.q.add(t * qdim + qh * m.head_dim as usize),
                        m.head_dim as usize,
                        ct,
                        st,
                    );
                }
                if !ced_skip_kv {
                    for qh in 0..m.n_kv_heads as usize {
                        crate::core::ops::rope_apply(
                            w.knew.add(t * (*e).kv_dim + qh * m.head_dim as usize),
                            m.head_dim as usize,
                            ct,
                            st,
                        );
                    }
                }
            }
            let _p_attn = if profile { time_now() } else { 0.0 };
            if let Some(dkv) = (*e).direct_kv.as_mut() {
                let _ps = if profile { time_now() } else { 0.0 };
                dkv.store_kv(li, m.scoring, w.knew, w.vnew, n_tokens, pos, lane);
                if profile {
                    (*e).prof.attn_store += time_now() - _ps;
                }
                let _pd = if profile { time_now() } else { 0.0 };
                let dkv_ref = (*e).direct_kv.as_ref().unwrap();
                let tier_ptr = (*e)
                    .lens_head_tier_mass
                    .as_mut_ptr()
                    .add(li * m.n_heads as usize);
                let tstart = (*e).trace_start;
                let tlen = (*e).trace_len;
                let trace_ptr = if tlen > 0 && !(*e).trace_buf.is_empty() {
                    (*e).trace_buf
                        .as_mut_ptr()
                        .add(li * m.n_heads as usize * tlen * tlen)
                } else {
                    std::ptr::null_mut()
                };
                direct_turbo_attend(
                    dkv_ref,
                    m,
                    li,
                    n_tokens,
                    pos,
                    lane,
                    w.q,
                    w.attn,
                    tier_ptr,
                    trace_ptr,
                    tstart,
                    tlen,
                    (*e).window,
                    (*e).recency_rate,
                    pool,
                );
                if profile {
                    (*e).prof.attn_disp += time_now() - _pd;
                }
            } else {
                for t in 0..n_tokens {
                    kv_store_lane(
                        e,
                        *lane.add(t) as usize,
                        li,
                        *pos.add(t) as usize,
                        w.knew.add(t * (*e).kv_dim),
                        w.vnew.add(t * (*e).kv_dim),
                    );
                }

                let _pd = if profile { time_now() } else { 0.0 };
                attention_layer(e, li, n_tokens, pos, lane, w.q, w.attn, &w, q_ready);
                if profile {
                    (*e).prof.attn_disp += time_now() - _pd;
                }
            }
            let hd = m.head_dim as usize;
            let n_heads = m.n_heads as usize;
            let last_attn = w.attn.add((n_tokens - 1) * qdim);
            for h in 0..n_heads {
                let hp = last_attn.add(h * hd);
                (*e).lens_head_attn_norm[li * n_heads + h] =
                    kernels::dot_f32(hp, hp, hd).sqrt();
            }
            let wo = *m.tensor(l.wo);
            let bo = (*e).w_bo.as_ptr().add(li * hidden);
            #[allow(unused_mut)]
            let mut used = false;
            #[cfg(feature = "candle")]
            if !_candle.is_null() {
                let cp = _candle as *mut crate::core::candle_ops::Candle;
                if unsafe { (*cp).matmul(&wo, w.attn, bo, n_tokens, w.x, true) } {
                    used = true;
                }
            }
            if !used && !ggml_ptr.is_null() {
                used = (*ggml_ptr).matmul_impl(
                    &wo,
                    w.attn,
                    wo.dims[0] as usize,
                    bo,
                    n_tokens,
                    w.x,
                    true,
                    pool,
                );
            }
            if !used {
                matmul_accumulate_bias(&wo, w.attn, bo, n_tokens, w.x, pool);
            }
            if profile {
                (*e).prof.attn += time_now() - _p_attn;
            }
        }

        parallel_rmsnorm(w.xn, w.x, n2, n_tokens, hidden, m.eps, pool);

        if !l.is_moe {
            let _p0 = if profile { time_now() } else { 0.0 };
            let gate = *m.tensor(l.gate);
            let up = *m.tensor(l.up);
            let jobs = [
                MatmulJob {
                    w: gate,
                    x: w.xn,
                    n_tokens,
                    y: w.mgate,
                    bias: std::ptr::null(),
                },
                MatmulJob {
                    w: up,
                    x: w.xn,
                    n_tokens,
                    y: w.mup,
                    bias: std::ptr::null(),
                },
            ];
            #[allow(unused_mut)]
            let mut used = false;
            #[cfg(feature = "candle")]
            if !_candle.is_null() {
                let cp = _candle as *mut crate::core::candle_ops::Candle;
                if unsafe { (*cp).matmul_batch(&jobs) } {
                    used = true;
                }
            }
            if !used && !ggml_ptr.is_null() {
                used = (*ggml_ptr).matmul_batch_impl(&jobs, None, false, pool);
            }
            if !used {
                matmul_batch(&jobs, pool);
            }
            parallel_swiglu(w.mgate, w.mup, n_tokens * m.ffn as usize, pool);
            let mut dw = *m.tensor(l.down);
            let need_pad = m.ffn_pad != m.ffn;
            if need_pad {
                dw.dims[0] = m.ffn_pad as u64;
            }
            #[allow(unused_mut)]
            let mut used = false;
            if !ggml_ptr.is_null() {
                used = (*ggml_ptr).matmul_impl(
                    &dw,
                    w.mgate,
                    m.ffn as usize,
                    std::ptr::null(),
                    n_tokens,
                    w.x,
                    true,
                    pool,
                );
            }
            if !used {
                let direct_pad = need_pad
                    && _candle.is_null()
                    && can_quantize_padded(dw.type_, m.ffn_pad as usize);
                let dx = if need_pad && !direct_pad {
                    pad_down_input(
                        (*e).down_pad.as_mut().unwrap().as_mut_ptr(),
                        w.mgate,
                        n_tokens,
                        m.ffn as usize,
                        m.ffn_pad as usize,
                    );
                    (*e).down_pad.as_ref().unwrap().as_ptr()
                } else {
                    w.mgate
                };
                #[cfg(feature = "candle")]
                if !_candle.is_null() {
                    let cp = _candle as *mut crate::core::candle_ops::Candle;
                    if unsafe { (*cp).matmul(&dw, dx, std::ptr::null(), n_tokens, w.x, true) } {
                        used = true;
                    }
                }
                if !used {
                    if direct_pad {
                        matmul_accumulate_padded(&dw, dx, m.ffn as usize, n_tokens, w.x, pool);
                    } else {
                        matmul_accumulate(&dw, dx, n_tokens, w.x, pool);
                    }
                }
            }
            if profile {
                (*e).prof.mlp += time_now() - _p0;
            }
        } else {
            let _p0 = if profile { time_now() } else { 0.0 };
            moe_forward(e, li, n_tokens, &w, profile, _candle, ggml_ptr);
            if profile {
                (*e).prof.moe += time_now() - _p0;
            }
        }
        if profile {
            (*e).prof.layers += 1;
        }
        let last_x = w.x.add((n_tokens - 1) * hidden);
        (*e).lens_layer_resid_norm[li] = kernels::dot_f32(last_x, last_x, hidden).sqrt();
        if (li & 3) == 3 {
            (*e).thermal.tick(pool);
        }
    }

    let top = *pos.add(n_tokens - 1) as i32 + 1;
    if (*e).n_lanes > 1 {
        if top > (*e).kv_len {
            (*e).kv_len = top;
        }
    } else {
        (*e).kv_len = top;
    }
    (*e).stat_forwards += 1;
    (*e).stat_tokens += n_tokens as u64;
    if m.key_lens || m.scoring == Scoring::Angular {
        (*e).lens_q_delta_valid = true;
    }

    if !logits.is_null() {
        let _p0 = if profile { time_now() } else { 0.0 };
        if all_logits {
            for t in 0..n_tokens {
                crate::core::ops::rmsnorm(
                    w.mlp_out.add(t * hidden),
                    w.x.add(t * hidden),
                    (*e).w_final.as_ptr(),
                    hidden,
                    m.eps,
                );
            }
            let lm = *m.tensor(m.lm_head);
            #[allow(unused_mut)]
            let mut used = false;
            #[cfg(feature = "candle")]
            if !_candle.is_null() {
                let cp = _candle as *mut crate::core::candle_ops::Candle;
                if unsafe { (*cp).matmul(&lm, w.mlp_out, std::ptr::null(), n_tokens, logits, false) }
                {
                    used = true;
                }
            }
            if !used && !ggml_ptr.is_null() {
                used = (*ggml_ptr).matmul_impl(
                    &lm,
                    w.mlp_out,
                    lm.dims[0] as usize,
                    std::ptr::null(),
                    n_tokens,
                    logits,
                    false,
                    pool,
                );
            }
            if !used {
                matmul(&lm, w.mlp_out, n_tokens, logits, pool);
            }
        } else {
            crate::core::ops::rmsnorm(
                w.xn,
                w.x.add((n_tokens - 1) * hidden),
                (*e).w_final.as_ptr(),
                hidden,
                m.eps,
            );
            let lm = *m.tensor(m.lm_head);
            let mut used = false;
            if !ggml_ptr.is_null() {
                used = (*ggml_ptr).matmul_impl(
                    &lm,
                    w.xn,
                    lm.dims[0] as usize,
                    std::ptr::null(),
                    1,
                    logits,
                    false,
                    pool,
                );
            }
            if !used {
                matmul(&lm, w.xn, 1, logits, pool);
            }
        }
        if profile {
            (*e).prof.lm += time_now() - _p0;
        }
    }
    NX_OK
}

unsafe fn moe_forward(
    e: *mut Engine,
    li: usize,
    n_tokens: usize,
    w: &EvalWs,
    _profile: bool,
    _candle: *mut (),
    ggml_ptr: *mut crate::core::ggml_ops::GgmlBackend,
) {
    let m = &(*e).m;
    let hidden = m.hidden as usize;
    let moe_k = (*e).moe_k as usize;
    let prof = (*e).profile;
    let t_route = if prof { crate::platform::time_now() } else { 0.0 };
    moe_route(e, li, w.xn, n_tokens, w);
    if prof {
        (*e).prof.moe_route += crate::platform::time_now() - t_route;
    }
    let n_experts = m.n_experts as usize;
    let mut counts = [0usize; NX_MAX_EXPERTS];
    let mut offsets = [0usize; NX_MAX_EXPERTS];
    let mut total = 0usize;
    for t in 0..n_tokens {
        for k in 0..moe_k {
            let ex = *w.moe_idx.add(t * moe_k + k);
            if ex >= 0 && (ex as usize) < n_experts {
                counts[ex as usize] += 1;
            }
        }
    }
    for ex in 0..n_experts {
        offsets[ex] = total;
        total += counts[ex];
    }
    let pool = &(*e).pool;

    if !(*e).no_batch && total > 0 && total <= (*e).route_cap {
        let mut cursor = offsets;
        let mut jobs: SmallVec<[MatmulJob; 32]> = SmallVec::with_capacity(n_experts * 2);
        let all_experts = moe_k >= n_experts && (*e).moe_min_weight <= 0.0;
        let no_gather = all_experts || n_tokens == 1;
        for t in 0..n_tokens {
            for k in 0..moe_k {
                let ex = *w.moe_idx.add(t * moe_k + k);
                if ex < 0 || ex as usize >= n_experts {
                    continue;
                }
                let idx = cursor[ex as usize];
                cursor[ex as usize] += 1;
                *w.sel_map.add(idx) = t as i32;
                *w.sel_w.add(idx) = *w.moe_w.add(t * moe_k + k);
                if !no_gather {
                    std::ptr::copy_nonoverlapping(
                        w.xn.add(t * hidden),
                        w.gather.add(idx * hidden),
                        hidden,
                    );
                }
            }
        }
        for ex in 0..n_experts {
            let count = counts[ex];
            let off = offsets[ex];
            if count == 0 {
                continue;
            }
            let eg = *m.tensor(m.layers[li].expert_gate[ex]);
            let eu = *m.tensor(m.layers[li].expert_up[ex]);
            let xsrc = if no_gather {
                w.xn
            } else {
                w.gather.add(off * hidden)
            };
            jobs.push(MatmulJob {
                w: eg,
                x: xsrc,
                n_tokens: count,
                y: w.mgate.add(off * m.moe_ffn as usize),
                bias: std::ptr::null(),
            });
            jobs.push(MatmulJob {
                w: eu,
                x: xsrc,
                n_tokens: count,
                y: w.mup.add(off * m.moe_ffn as usize),
                bias: std::ptr::null(),
            });
        }
        #[allow(unused_mut)]
        let mut used = false;
        #[cfg(feature = "candle")]
        if !_candle.is_null() {
            let cp = _candle as *mut crate::core::candle_ops::Candle;
            if unsafe { (*cp).matmul_batch(&jobs) } {
                used = true;
            }
        }
        if !used && !ggml_ptr.is_null() {
            used = (*ggml_ptr).matmul_batch_impl(&jobs, None, false, pool);
        }
        if !used {
            matmul_batch(&jobs, pool);
        }
        let t_mid = if prof { crate::platform::time_now() } else { 0.0 };
        if prof {
            (*e).prof.moe_gateup += t_mid - t_route;
        }
        parallel_swiglu(w.mgate, w.mup, total * m.moe_ffn as usize, pool);
        jobs.clear();
        let need_pad = m.moe_ffn_pad != m.moe_ffn;
        #[allow(unused_mut)]
        let mut used = false;
        if !ggml_ptr.is_null() {
            for ex in 0..n_experts {
                let count = counts[ex];
                let off = offsets[ex];
                if count == 0 {
                    continue;
                }
                let dx = w.mgate.add(off * m.moe_ffn as usize);
                let mut dw = *m.tensor(m.layers[li].expert_down[ex]);
                if need_pad {
                    dw.dims[0] = m.moe_ffn_pad as u64;
                }
                jobs.push(MatmulJob {
                    w: dw,
                    x: dx,
                    n_tokens: count,
                    y: w.mbuf.add(off * hidden),
                    bias: std::ptr::null(),
                });
            }
            used = (*ggml_ptr).matmul_batch_impl(&jobs, Some(m.moe_ffn as usize), false, pool);
            if !used {
                jobs.clear();
            }
        }
        if !used {
            let mut direct_pad = need_pad && _candle.is_null();
            if direct_pad {
                for ex in 0..n_experts {
                    if counts[ex] > 0 {
                        let dw = m.tensor(m.layers[li].expert_down[ex]);
                        if !can_quantize_padded(dw.type_, m.moe_ffn_pad as usize) {
                            direct_pad = false;
                            break;
                        }
                    }
                }
            }
            for ex in 0..n_experts {
                let count = counts[ex];
                let off = offsets[ex];
                if count == 0 {
                    continue;
                }
                let mut dx = w.mgate.add(off * m.moe_ffn as usize);
                let mut dw = *m.tensor(m.layers[li].expert_down[ex]);
                if need_pad {
                    dw.dims[0] = m.moe_ffn_pad as u64;
                    if !direct_pad {
                        let px = (*e)
                            .down_pad
                            .as_mut()
                            .unwrap()
                            .as_mut_ptr()
                            .add(off * m.moe_ffn_pad as usize);
                        pad_down_input(px, dx, count, m.moe_ffn as usize, m.moe_ffn_pad as usize);
                        dx = px;
                    }
                }
                jobs.push(MatmulJob {
                    w: dw,
                    x: dx,
                    n_tokens: count,
                    y: w.mbuf.add(off * hidden),
                    bias: std::ptr::null(),
                });
            }
            #[cfg(feature = "candle")]
            if !_candle.is_null() {
                let cp = _candle as *mut crate::core::candle_ops::Candle;
                if unsafe { (*cp).matmul_batch(&jobs) } {
                    used = true;
                }
            }
            if !used {
                if direct_pad {
                    matmul_batch_padded(&jobs, m.moe_ffn as usize, pool);
                } else {
                    matmul_batch(&jobs, pool);
                }
            }
        }
        if prof {
            (*e).prof.moe_down += crate::platform::time_now() - t_mid;
        }
        let t_axpy = if prof { crate::platform::time_now() } else { 0.0 };
        if all_experts
            && n_experts == 4
            && counts[0] == n_tokens
            && counts[1] == n_tokens
            && counts[2] == n_tokens
            && counts[3] == n_tokens
        {
            parallel_moe_combine4(
                w.x,
                w.mbuf.add(offsets[0] * hidden),
                w.sel_w.add(offsets[0]),
                w.mbuf.add(offsets[1] * hidden),
                w.sel_w.add(offsets[1]),
                w.mbuf.add(offsets[2] * hidden),
                w.sel_w.add(offsets[2]),
                w.mbuf.add(offsets[3] * hidden),
                w.sel_w.add(offsets[3]),
                n_tokens,
                hidden,
                pool,
            );
        } else {
            for ex in 0..n_experts {
                let count = counts[ex];
                let off = offsets[ex];
                for i2 in 0..count {
                    let idx = off + i2;
                    let tok = *w.sel_map.add(idx) as usize;
                    kernels::axpy_f32(
                        w.x.add(tok * hidden),
                        w.mbuf.add(idx * hidden),
                        *w.sel_w.add(idx),
                        hidden,
                    );
                }
            }
        }
        if prof {
            (*e).prof.moe_axpy += crate::platform::time_now() - t_axpy;
        }
    } else {
        for ex in 0..n_experts {
            let mut count = 0usize;
            for t in 0..n_tokens {
                let wt = moe_weight_for(e, t, ex as i32, w);
                if wt > 0.0 {
                    *w.sel_map.add(count) = t as i32;
                    *w.sel_w.add(count) = wt;
                    std::ptr::copy_nonoverlapping(
                        w.xn.add(t * hidden),
                        w.gather.add(count * hidden),
                        hidden,
                    );
                    count += 1;
                }
            }
            if count == 0 {
                continue;
            }
            let eg = *m.tensor(m.layers[li].expert_gate[ex]);
            let eu = *m.tensor(m.layers[li].expert_up[ex]);
            matmul(&eg, w.gather, count, w.mgate, pool);
            matmul(&eu, w.gather, count, w.mup, pool);
            parallel_swiglu(w.mgate, w.mup, count * m.moe_ffn as usize, pool);
            let mut dx = w.mgate;
            let mut dw = *m.tensor(m.layers[li].expert_down[ex]);
            let need_pad = m.moe_ffn_pad != m.moe_ffn;
            let direct_pad = need_pad && can_quantize_padded(dw.type_, m.moe_ffn_pad as usize);
            if need_pad {
                dw.dims[0] = m.moe_ffn_pad as u64;
                if !direct_pad {
                    pad_down_input(
                        (*e).down_pad.as_mut().unwrap().as_mut_ptr(),
                        w.mgate,
                        count,
                        m.moe_ffn as usize,
                        m.moe_ffn_pad as usize,
                    );
                    dx = (*e).down_pad.as_mut().unwrap().as_mut_ptr();
                }
            }
            if direct_pad {
                matmul_padded(&dw, dx, m.moe_ffn as usize, count, w.mbuf, pool);
            } else {
                matmul(&dw, dx, count, w.mbuf, pool);
            }
            for i in 0..count {
                let tok = *w.sel_map.add(i) as usize;
                kernels::axpy_f32(
                    w.x.add(tok * hidden),
                    w.mbuf.add(i * hidden),
                    *w.sel_w.add(i),
                    hidden,
                );
            }
        }
    }
}

struct ParRmsArgs {
    out: *mut f32,
    x: *const f32,
    weight: *const f32,
    n_tokens: usize,
    hidden: usize,
    eps: f32,
}

unsafe fn par_rmsnorm_worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const ParRmsArgs);
    let per = (a.n_tokens + nthreads - 1) / nthreads;
    let start = (tid * per).min(a.n_tokens);
    let end = (start + per).min(a.n_tokens);
    for t in start..end {
        crate::core::ops::rmsnorm(
            a.out.add(t * a.hidden),
            a.x.add(t * a.hidden),
            a.weight,
            a.hidden,
            a.eps,
        );
    }
}

unsafe fn parallel_rmsnorm(
    out: *mut f32,
    x: *const f32,
    weight: *const f32,
    n_tokens: usize,
    hidden: usize,
    eps: f32,
    pool: &Option<Pool>,
) {
    if let Some(p) = pool {
        if p.threads() > 1 && n_tokens >= 16 {
            let args = ParRmsArgs {
                out,
                x,
                weight,
                n_tokens,
                hidden,
                eps,
            };
            p.parallel(par_rmsnorm_worker, &args as *const ParRmsArgs as *const u8);
            return;
        }
    }
    for t in 0..n_tokens {
        crate::core::ops::rmsnorm(out.add(t * hidden), x.add(t * hidden), weight, hidden, eps);
    }
}

struct ParSwigluArgs {
    gate: *mut f32,
    up: *const f32,
    n: usize,
}

unsafe fn par_swiglu_worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const ParSwigluArgs);
    let raw = (a.n + nthreads - 1) / nthreads;
    let chunk = (raw + 7) & !7;
    let start = (tid * chunk).min(a.n);
    let end = (start + chunk).min(a.n);
    if start < end {
        kernels::swiglu(a.gate.add(start), a.up.add(start), end - start);
    }
}

unsafe fn parallel_swiglu(gate: *mut f32, up: *const f32, n: usize, pool: &Option<Pool>) {
    if let Some(p) = pool {
        if p.threads() > 1 && n >= 65_536 {
            let args = ParSwigluArgs { gate, up, n };
            p.parallel(par_swiglu_worker, &args as *const ParSwigluArgs as *const u8);
            return;
        }
    }
    kernels::swiglu(gate, up, n);
}

struct ParCombine4Args {
    dst: *mut f32,
    m0: *const f32,
    w0: *const f32,
    m1: *const f32,
    w1: *const f32,
    m2: *const f32,
    w2: *const f32,
    m3: *const f32,
    w3: *const f32,
    n_tokens: usize,
    hidden: usize,
}

unsafe fn par_combine4_worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const ParCombine4Args);
    let per = (a.n_tokens + nthreads - 1) / nthreads;
    let start = (tid * per).min(a.n_tokens);
    let end = (start + per).min(a.n_tokens);
    for t in start..end {
        let off = t * a.hidden;
        kernels::moe_combine4_f32(
            a.dst.add(off),
            a.m0.add(off),
            *a.w0.add(t),
            a.m1.add(off),
            *a.w1.add(t),
            a.m2.add(off),
            *a.w2.add(t),
            a.m3.add(off),
            *a.w3.add(t),
            a.hidden,
        );
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn parallel_moe_combine4(
    dst: *mut f32,
    m0: *const f32,
    w0: *const f32,
    m1: *const f32,
    w1: *const f32,
    m2: *const f32,
    w2: *const f32,
    m3: *const f32,
    w3: *const f32,
    n_tokens: usize,
    hidden: usize,
    pool: &Option<Pool>,
) {
    if let Some(p) = pool {
        if p.threads() > 1 && n_tokens >= 16 {
            let args = ParCombine4Args {
                dst,
                m0,
                w0,
                m1,
                w1,
                m2,
                w2,
                m3,
                w3,
                n_tokens,
                hidden,
            };
            p.parallel(
                par_combine4_worker,
                &args as *const ParCombine4Args as *const u8,
            );
            return;
        }
    }
    for t in 0..n_tokens {
        let off = t * hidden;
        kernels::moe_combine4_f32(
            dst.add(off),
            m0.add(off),
            *w0.add(t),
            m1.add(off),
            *w1.add(t),
            m2.add(off),
            *w2.add(t),
            m3.add(off),
            *w3.add(t),
            hidden,
        );
    }
}

unsafe fn pad_down_input(
    dst: *mut f32,
    src: *const f32,
    n_tokens: usize,
    native: usize,
    padded: usize,
) {
    let pad_elems = padded - native;
    for row in 0..n_tokens {
        std::ptr::copy_nonoverlapping(src.add(row * native), dst.add(row * padded), native);
        std::ptr::write_bytes(dst.add(row * padded + native), 0, pad_elems);
    }
}

unsafe fn lookahead_generate(
    e: *mut Engine,
    prefill_logits: &mut [f32],
    rng: &mut u64,
    params: &SamplerParams,
    out: &mut [i32],
    mut on_token: Option<&mut dyn FnMut(i32) -> bool>,
) -> NxResult<usize> {
    let cap = nx_min_i(nx_max_i((*e).max_candidates, 1), NX_MAX_EXPERTS as i32) as usize;
    let vocab = (*e).m.vocab as usize;
    let out_cap = out.len();
    let max_tokens = out_cap as i32;

    let mut hist: Vec<i32> = (*e).prefix_tokens[..(*e).prefix_len].to_vec();
    let mut ng = Ngram::create(2, 3, 200000).map_err(|_| NxError::nomem("ngram"))?;
    let n_prompt = (*e).prefix_len as i32;
    let mut all_logits = vec![0.0f32; (cap + 1) * vocab];
    let mut cand = [0i32; NX_MAX_EXPERTS];
    let mut feed = [0i32; NX_MAX_EXPERTS + 1];
    let mut generated = 0usize;
    let mut covered = n_prompt as usize;
    let mut pending;
    let mut stop = false;
    let mut vh: Vec<i32> = Vec::with_capacity(out_cap + cap);
    let mut sbuf = SampleBuf::new(vocab);
    let mut win_prop = 0u64;
    let mut win_acc = 0u64;
    let mut spec_on = true;
    ng.observe(&hist, 0);

    pending = {
        vh.clear();
        vh.extend_from_slice(&out[..generated]);
        sample_buf(prefill_logits, params, &vh, rng, &mut sbuf)
    };
    hist.push(pending);
    out[generated] = pending;
    generated += 1;
    ng.observe(&hist, hist.len() as i32 - 1);
    if let Some(cb) = on_token.as_deref_mut() {
        if cb(pending) {
            stop = true;
        }
    }
    if pending == NX_TOKEN_IM_END || pending == NX_TOKEN_ENDOFTEXT {
        stop = true;
    }
    while !stop && generated < max_tokens as usize && generated < out_cap {
        if covered >= (*e).ctx as usize {
            break;
        }
        let room = (*e).ctx as usize - covered - 1;
        let limit = if spec_on { nx_min(cap, room) } else { 0 };
        let ncand = if limit > 0 {
            ng.propose(&hist, limit as i32, &mut cand).max(0) as usize
        } else {
            0
        };
        feed[0] = pending;
        for i in 0..ncand {
            feed[i + 1] = cand[i];
        }
        let nf = ncand + 1;
        let d0 = time_now();
        let rc = if nf == 1 {
            eval_chunk(e, feed.as_ptr(), 1, covered, all_logits.as_mut_ptr(), false)
        } else {
            eval_chunk(e, feed.as_ptr(), nf, covered, all_logits.as_mut_ptr(), true)
        };
        (*e).last_decode_s += time_now() - d0;
        if rc != NX_OK {
            return Err(NxError::new(rc, "lookahead eval failed"));
        }
        (*e).stat_proposed += ncand as u64;

        vh.clear();
        vh.extend_from_slice(&out[..generated]);
        vh.resize(generated + ncand, 0);
        let mut accepted = 0usize;
        let mut mismatch = false;
        let mut correction = 0i32;
        for i in 0..ncand {
            if i > 0 {
                vh[generated + i - 1] = cand[i - 1];
            }
            let pick = sample_buf(
                &all_logits[i * vocab..(i + 1) * vocab],
                params,
                &vh[..generated + i],
                rng,
                &mut sbuf,
            );
            if pick != cand[i] {
                correction = pick;
                mismatch = true;
                break;
            }
            accepted += 1;
        }
        if !mismatch {
            if ncand > 0 {
                vh[generated + ncand - 1] = cand[ncand - 1];
            }
            correction = sample_buf(
                &all_logits[ncand * vocab..(ncand + 1) * vocab],
                params,
                &vh[..generated + ncand],
                rng,
                &mut sbuf,
            );
        }
        (*e).stat_accepted += accepted as u64;
        win_prop += ncand as u64;
        win_acc += accepted as u64;
        if win_prop >= 8 && win_acc * 2 < win_prop {
            spec_on = false;
        }
        let keep = covered + 1 + accepted;
        (*e).kv_truncate(keep as i32)?;
        covered = keep;

        for i in 0..accepted {
            if stop || generated >= max_tokens as usize || generated >= out_cap {
                break;
            }
            let tok = cand[i];
            hist.push(tok);
            out[generated] = tok;
            generated += 1;
            ng.observe(&hist, hist.len() as i32 - 1);
            if let Some(cb) = on_token.as_deref_mut() {
                if cb(tok) {
                    stop = true;
                }
            }
            if tok == NX_TOKEN_IM_END || tok == NX_TOKEN_ENDOFTEXT {
                stop = true;
            }
        }
        if !stop && generated < max_tokens as usize && generated < out_cap {
            let tok = correction;
            hist.push(tok);
            out[generated] = tok;
            generated += 1;
            ng.observe(&hist, hist.len() as i32 - 1);
            if let Some(cb) = on_token.as_deref_mut() {
                if cb(tok) {
                    stop = true;
                }
            }
            if tok == NX_TOKEN_IM_END || tok == NX_TOKEN_ENDOFTEXT {
                stop = true;
            }
            pending = correction;
        } else {
            pending = correction;
        }
    }

    if covered > hist.len() {
        (*e).kv_truncate(hist.len() as i32)?;
    }
    Ok(generated)
}

#[allow(dead_code)]
fn _unused(_: *const c_void, _: f32) {}
