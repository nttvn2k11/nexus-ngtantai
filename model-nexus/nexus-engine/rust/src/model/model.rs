use crate::core::dtype::DType;
use crate::core::tensor::Tensor;
use crate::error::*;
use crate::gguf::gguf::{Gguf, GgufTensor, GgufValue};

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Scoring {
    Dot,
    Angular,
    LensDot,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum KvCompressQuant {
    None,
    Int8,
    Int4,
    Fp4,
    Nf4,
    Nf3,
    Int2,
    Nf2,
    Ternary,
    Int1,
}

impl KvCompressQuant {
    pub fn from_str_opt(s: &str) -> Self {
        match s {
            "int8" => Self::Int8,
            "int4" => Self::Int4,
            "fp4" => Self::Fp4,
            "nf4" => Self::Nf4,
            "nf3" => Self::Nf3,
            "int2" => Self::Int2,
            "nf2" => Self::Nf2,
            "ternary" => Self::Ternary,
            "int1" => Self::Int1,
            _ => Self::None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Int8 => "int8",
            Self::Int4 => "int4",
            Self::Fp4 => "fp4",
            Self::Nf4 => "nf4",
            Self::Nf3 => "nf3",
            Self::Int2 => "int2",
            Self::Nf2 => "nf2",
            Self::Ternary => "ternary",
            Self::Int1 => "int1",
        }
    }

    pub fn packed_bytes(self, dim: usize) -> usize {
        match self {
            Self::None => dim * 2,
            Self::Int8 => dim,
            Self::Int4 | Self::Fp4 | Self::Nf4 => (dim + 1) / 2,
            Self::Nf3 => (dim * 3 + 7) / 8,
            Self::Int2 | Self::Nf2 => (dim + 3) / 4,
            Self::Ternary => (dim + 4) / 5,
            Self::Int1 => (dim + 7) / 8,
        }
    }
}

#[derive(Clone, Default)]
pub struct Layer {
    pub attn_norm: usize,
    pub post_norm: usize,
    pub wq: usize,
    pub bq: usize,
    pub wk: usize,
    pub bk: usize,
    pub wv: usize,
    pub bv: usize,
    pub wo: usize,
    pub bo: usize,
    pub key_lens: Option<usize>,
    pub lens_gate: Option<usize>,
    pub log_temperature: Option<usize>,
    pub kv_down: Option<usize>,
    pub kv_compress_norm: Option<usize>,
    pub kv_up: Option<usize>,
    pub kv_up_bias: Option<usize>,
    pub is_moe: bool,
    pub gate: usize,
    pub up: usize,
    pub down: usize,
    pub expert_gate: Vec<usize>,
    pub expert_up: Vec<usize>,
    pub expert_down: Vec<usize>,
    pub prototypes: Option<usize>,
    pub expert_gain: Option<usize>,
    pub route_bias: Option<usize>,
}

pub struct Model {
    pub gguf: Gguf,
    pub tensors: Vec<Tensor>,
    pub path: String,
    pub arch: String,
    pub n_layers: i32,
    pub hidden: i32,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub vocab: i32,
    pub ffn: i32,
    pub ffn_pad: i32,
    pub n_experts: i32,
    pub n_experts_used: i32,
    pub moe_ffn: i32,
    pub moe_ffn_pad: i32,
    pub context_length: i32,
    pub eps: f32,
    pub rope_theta: f32,
    pub temperature_max: f32,
    pub scoring: Scoring,
    pub key_lens: bool,
    pub lens_gate: bool,
    pub norm_offset: bool,
    pub tie_embeddings: bool,
    pub dense_equivalent: bool,
    pub dense_layer: Vec<bool>,
    pub layers: Vec<Layer>,
    pub embed: usize,
    pub final_norm: usize,
    pub lm_head: usize,
    pub n_dense_layers: i32,
    pub n_moe_layers: i32,
    pub kv_compress_dim: usize,
    pub kv_compress_mode: String,
    pub kv_compress_quant: KvCompressQuant,
    pub kv_compress_hadamard: bool,
    pub kv_compress_unit_norm: bool,
    pub kv_share_group_size: usize,
    pub kv_compress_sink_tokens: usize,
    pub kv_compress_recent_tokens: usize,
    pub kv_compress_pool_stride: usize,
    pub ultra_kv_active: bool,
    pub ced_enabled: bool,
    pub ced_encoder_layers: usize,
    pub ced_share_global_kv: bool,
    pub ced_value_lens: bool,
}

impl Model {
    #[inline]
    pub fn tensor(&self, idx: usize) -> &Tensor {
        &self.tensors[idx]
    }
    #[inline]
    pub fn gguf_tensor(&self, idx: usize) -> &GgufTensor {
        &self.gguf.tensors[idx]
    }
    #[inline]
    pub fn layer_is_dense(&self, layer: usize) -> bool {
        layer < self.dense_layer.len() && self.dense_layer[layer]
    }

    pub fn summary(&self) -> String {
        let total = self.gguf.tensors.len();
        let mut type_list = String::new();
        let mut seen: Vec<DType> = Vec::new();
        let mut total_bytes: u64 = 0;
        for t in &self.gguf.tensors {
            total_bytes += t.n_bytes;
            let ty = DType::from_u32(t.type_).unwrap_or(DType::F32);
            if !seen.contains(&ty) && seen.len() < 16 {
                seen.push(ty);
                if !type_list.is_empty() {
                    type_list.push(',');
                }
                type_list.push_str(ty.type_name());
            }
        }
        let scoring = match self.scoring {
            Scoring::LensDot => "lens_dot",
            Scoring::Angular => "angular",
            Scoring::Dot => "dot_product",
        };
        let ced_info = if self.ced_enabled && self.ced_encoder_layers > 0 {
            format!(
                " ced_enc={} ced_share={} ced_vlens={}",
                self.ced_encoder_layers,
                self.ced_share_global_kv as i32,
                self.ced_value_lens as i32,
            )
        } else {
            String::new()
        };
        format!(
            "arch={arch} layers={layers} hidden={hidden} heads={heads} kv_heads={kvh} head_dim={hd} vocab={vocab}\n\
             ffn={ffn} moe_ffn={moe} experts={experts} top_k={topk} dense_layers={dense} scoring={scoring}\n\
             context={ctx} rope_theta={theta:.1} rms_eps={eps:.2e} key_lens={kl} lens_gate={lg}{ced}\n\
             tensors={nt} payload={payload:.2} GiB types={types}\n",
            arch = self.arch,
            layers = self.n_layers,
            hidden = self.hidden,
            heads = self.n_heads,
            kvh = self.n_kv_heads,
            hd = self.head_dim,
            vocab = self.vocab,
            ffn = self.ffn,
            moe = self.moe_ffn,
            experts = self.n_experts,
            topk = self.n_experts_used,
            dense = self.n_dense_layers,
            scoring = scoring,
            ctx = self.context_length,
            theta = self.rope_theta,
            eps = self.eps,
            kl = self.key_lens as i32,
            lg = self.lens_gate as i32,
            ced = ced_info,
            nt = total,
            payload = total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            types = type_list,
        )
    }
}

fn require_kv(g: &Gguf, key: &str, type_: u32) -> NxResult<()> {
    match g.find_kv(key) {
        None => Err(NxError::format(format!(
            "GGUF metadata: required key '{}' is missing (refusing to guess a default)",
            key
        ))),
        Some(kv) => {
            let got = kv.value.type_code();
            if got != type_ && !(type_ == 4 && got == 5) {
                return Err(NxError::format(format!(
                    "GGUF metadata: key '{}' has type {}, expected {}",
                    key, got, type_
                )));
            }
            Ok(())
        }
    }
}

fn guard_config(g: &Gguf) -> NxResult<()> {
    let required: &[(&str, u32)] = &[
        ("general.architecture", 8),
        ("nexus.context_length", 4),
        ("nexus.embedding_length", 4),
        ("nexus.block_count", 4),
        ("nexus.feed_forward_length", 4),
        ("nexus.attention.head_count", 4),
        ("nexus.attention.head_count_kv", 4),
        ("nexus.rope.freq_base", 6),
        ("nexus.attention.head_dimension", 4),
        ("nexus.attention.layer_norm_rms_epsilon", 6),
        ("nexus.attention.scoring", 8),
        ("nexus.attention.key_lens", 7),
        ("nexus.attention.lens_gate", 7),
        ("nexus.attention.temperature_max", 6),
        ("nexus.norm_offset", 7),
        ("nexus.scaled_embeddings", 7),
        ("nexus.tie_embeddings", 7),
        ("nexus.expert_count", 4),
        ("nexus.expert_used_count", 4),
        ("nexus.expert_feed_forward_length", 4),
        ("nexus.moe.dense_layers", 8),
    ];
    for (key, t) in required {
        require_kv(g, key, *t)?;
    }
    if g.get_bool("nexus.scaled_embeddings", false) {
        return Err(NxError::format(
            "nexus.scaled_embeddings=true is not supported",
        ));
    }
    Ok(())
}

#[inline]
fn find(m: &Model, name: &str) -> Option<usize> {
    m.gguf.find_tensor(name)
}

fn expect_tensor(m: &Model, name: &str, ndims: u32, dims: &[u64]) -> NxResult<usize> {
    let idx = find(m, name).ok_or_else(|| NxError::format(format!("missing tensor: {}", name)))?;
    let t = m.tensor(idx);
    if t.ndims != ndims {
        return Err(NxError::format(format!(
            "tensor {} has {} dims, expected {}",
            name, t.ndims, ndims
        )));
    }
    for i in 0..ndims as usize {
        if t.dims[i] != dims[i] {
            return Err(NxError::format(format!(
                "tensor {} dim {} is {}, expected {}",
                name, i, t.dims[i], dims[i]
            )));
        }
    }
    Ok(idx)
}

fn expect_down(m: &Model, name: &str, native: i32, pad_out: &mut i32) -> NxResult<usize> {
    let idx = find(m, name).ok_or_else(|| NxError::format(format!("missing tensor: {}", name)))?;
    let t = m.tensor(idx);
    if t.ndims != 2 || t.dims[1] as i32 != m.hidden {
        return Err(NxError::format(format!(
            "tensor {} has unexpected shape",
            name
        )));
    }
    let cols = t.dims[0];
    if cols as i32 == native {
        return Ok(idx);
    }
    let block = t.type_.type_block();
    if block > 1
        && cols > native as u64
        && cols <= native as u64 + (block as u64 - 1)
        && cols % (block as u64) == 0
        && (*pad_out == native || *pad_out == cols as i32)
    {
        *pad_out = cols as i32;
        return Ok(idx);
    }
    Err(NxError::format(format!(
        "tensor {} has {} columns, expected {} or a sub-block of padding",
        name, cols, native
    )))
}

fn parse_dense_layers(n_layers: i32, spec: &str, dense: &mut [bool]) -> NxResult<i32> {
    let mut count = 0i32;
    let mut p = spec;
    while !p.is_empty() {
        let end = p
            .find(|c: char| !(c.is_ascii_digit() || c == '-'))
            .unwrap_or(p.len());
        let tok = &p[..end];
        if tok.is_empty() {
            return Err(NxError::format(format!(
                "invalid nexus.moe.dense_layers entry near '{}'",
                p
            )));
        }
        let v: i64 = tok.parse().map_err(|_| {
            NxError::format(format!("invalid nexus.moe.dense_layers entry near '{}'", p))
        })?;
        if v < 0 || v >= n_layers as i64 {
            return Err(NxError::format(format!(
                "invalid nexus.moe.dense_layers entry near '{}'",
                p
            )));
        }
        dense[v as usize] = true;
        count += 1;
        p = &p[end..];
        while p.starts_with(',') || p.starts_with(' ') {
            p = &p[1..];
        }
    }
    Ok(count)
}

fn resolve_layer(m: &mut Model, li: usize) -> NxResult<Layer> {
    let mut l = Layer::default();
    let hidden = m.hidden as u64;
    let qdim = (m.n_heads * m.head_dim) as u64;
    let kvdim = (m.n_kv_heads * m.head_dim) as u64;
    let dense = m.dense_layer[li];
    let n_experts = m.n_experts;

    l.wq = expect_tensor(
        m,
        &format!("model.layers.{}.self_attn.q_proj.weight", li),
        2,
        &[hidden, qdim],
    )?;
    l.bq = expect_tensor(
        m,
        &format!("model.layers.{}.self_attn.q_proj.bias", li),
        1,
        &[qdim],
    )?;
    l.wk = expect_tensor(
        m,
        &format!("model.layers.{}.self_attn.k_proj.weight", li),
        2,
        &[hidden, kvdim],
    )?;
    l.bk = expect_tensor(
        m,
        &format!("model.layers.{}.self_attn.k_proj.bias", li),
        1,
        &[kvdim],
    )?;
    l.wv = expect_tensor(
        m,
        &format!("model.layers.{}.self_attn.v_proj.weight", li),
        2,
        &[hidden, kvdim],
    )?;
    l.bv = expect_tensor(
        m,
        &format!("model.layers.{}.self_attn.v_proj.bias", li),
        1,
        &[kvdim],
    )?;
    l.wo = expect_tensor(
        m,
        &format!("model.layers.{}.self_attn.o_proj.weight", li),
        2,
        &[qdim, hidden],
    )?;
    l.bo = expect_tensor(
        m,
        &format!("model.layers.{}.self_attn.o_proj.bias", li),
        1,
        &[hidden],
    )?;
    l.attn_norm = expect_tensor(
        m,
        &format!("model.layers.{}.input_layernorm.weight", li),
        1,
        &[hidden],
    )?;
    l.post_norm = expect_tensor(
        m,
        &format!("model.layers.{}.post_attention_layernorm.weight", li),
        1,
        &[hidden],
    )?;

    if m.key_lens {
        let ld = m.head_dim as u64;
        let nh = m.n_heads as u64;
        let name = format!("model.layers.{}.self_attn.key_lens", li);
        let idx = find(m, &name)
            .ok_or_else(|| NxError::format(format!("missing tensor: {}", name)))?;
        let t = m.tensor(idx);
        let ok = t.ndims == 3
            && ((t.dims[0] == ld && t.dims[1] == ld && t.dims[2] == nh)
                || (t.dims[0] == nh && t.dims[1] == ld && t.dims[2] == ld));
        if !ok {
            return Err(NxError::format(format!(
                "tensor {} has unexpected shape [{}, {}, {}], expected [{}, {}, {}] or [{}, {}, {}]",
                name, t.dims[0], t.dims[1], t.dims[2], ld, ld, nh, nh, ld, ld
            )));
        }
        l.key_lens = Some(idx);
    }
    if m.lens_gate || m.scoring == Scoring::Angular {
        let dims = [m.n_heads as u64];
        let name = format!("model.layers.{}.self_attn.lens_gate", li);
        if find(m, &name).is_some() {
            l.lens_gate = Some(expect_tensor(m, &name, 1, &dims)?);
        }
        let name = format!("model.layers.{}.self_attn.log_temperature", li);
        if find(m, &name).is_some() {
            l.log_temperature = Some(expect_tensor(m, &name, 1, &dims)?);
        }
    }

    if m.kv_compress_dim > 0 {
        let dc = m.kv_compress_dim as u64;
        let group = m.kv_share_group_size.max(1);
        let is_producer = li % group == 0;
        if is_producer {
            let down_name = format!("model.layers.{}.self_attn.kv_down_proj.weight", li);
            if find(m, &down_name).is_some() {
                l.kv_down = Some(expect_tensor(m, &down_name, 2, &[hidden, dc])?);
            }
            let norm_name = format!("model.layers.{}.self_attn.kv_compress_norm.weight", li);
            if !m.kv_compress_unit_norm && find(m, &norm_name).is_some() {
                l.kv_compress_norm = Some(expect_tensor(m, &norm_name, 1, &[dc])?);
            }
        }
        let up_name = format!("model.layers.{}.self_attn.kv_up_proj.weight", li);
        if find(m, &up_name).is_some() {
            l.kv_up = Some(expect_tensor(m, &up_name, 2, &[dc, 2 * kvdim])?);
        }
        let up_bias_name = format!("model.layers.{}.self_attn.kv_up_proj.bias", li);
        if find(m, &up_bias_name).is_some() {
            l.kv_up_bias = Some(expect_tensor(m, &up_bias_name, 1, &[2 * kvdim])?);
        }
    }

    l.is_moe = !dense;
    if dense {
        l.gate = expect_tensor(
            m,
            &format!("model.layers.{}.mlp.gate_proj.weight", li),
            2,
            &[hidden, m.ffn as u64],
        )?;
        l.up = expect_tensor(
            m,
            &format!("model.layers.{}.mlp.up_proj.weight", li),
            2,
            &[hidden, m.ffn as u64],
        )?;
        let name = format!("model.layers.{}.mlp.down_proj.weight", li);
        let native = m.ffn;
        let mut pad = m.ffn_pad;
        l.down = expect_down(m, &name, native, &mut pad)?;
        m.ffn_pad = pad;
    } else {
        l.expert_gate = Vec::with_capacity(n_experts as usize);
        l.expert_up = Vec::with_capacity(n_experts as usize);
        l.expert_down = Vec::with_capacity(n_experts as usize);
        for e in 0..n_experts {
            l.expert_gate.push(expect_tensor(
                m,
                &format!("model.layers.{}.mlp.experts.{}.gate_proj.weight", li, e),
                2,
                &[hidden, m.moe_ffn as u64],
            )?);
            l.expert_up.push(expect_tensor(
                m,
                &format!("model.layers.{}.mlp.experts.{}.up_proj.weight", li, e),
                2,
                &[hidden, m.moe_ffn as u64],
            )?);
        }
        for e in 0..n_experts {
            let name = format!("model.layers.{}.mlp.experts.{}.down_proj.weight", li, e);
            let native = m.moe_ffn;
            let mut pad = m.moe_ffn_pad;
            l.expert_down.push(expect_down(m, &name, native, &mut pad)?);
            m.moe_ffn_pad = pad;
        }
        l.prototypes = Some(expect_tensor(
            m,
            &format!("model.layers.{}.mlp.expert_prototypes", li),
            2,
            &[hidden, n_experts as u64],
        )?);
        let name = format!("model.layers.{}.mlp.expert_gain", li);
        if find(m, &name).is_some() {
            l.expert_gain = Some(expect_tensor(m, &name, 1, &[n_experts as u64])?);
        }
        let name = format!("model.layers.{}.mlp.route_bias", li);
        if find(m, &name).is_some() {
            l.route_bias = Some(expect_tensor(m, &name, 1, &[n_experts as u64])?);
        }
    }
    Ok(l)
}

pub fn load(path: &str) -> NxResult<Model> {
    if crate::model::bans::is_banned_model_path(path) {
        return Err(NxError::format(format!(
            "model '{}' is banned by policy",
            path
        )));
    }
    let gguf = Gguf::open(path)?;
    let model_name = gguf.get_str("general.name", "");
    if crate::model::bans::is_banned_model_id(&model_name) {
        return Err(NxError::format(format!(
            "model '{}' is banned by policy",
            model_name
        )));
    }
    guard_config(&gguf)?;

    let tensors: Vec<Tensor> = gguf
        .tensors
        .iter()
        .map(|t| Tensor {
            name: None,
            type_: DType::from_u32(t.type_).unwrap_or(DType::F32),
            ndims: t.ndims,
            dims: t.dims,
            data: t.data,
            n_elements: t.n_elements,
        })
        .collect();

    let arch = match gguf.find_kv("general.architecture") {
        Some(kv) => match &kv.value {
            GgufValue::Str(s) => String::from_utf8_lossy(s).into_owned(),
            _ => return Err(NxError::format("GGUF has no general.architecture")),
        },
        None => return Err(NxError::format("GGUF has no general.architecture")),
    };
    if arch != "nexus" {
        return Err(NxError::format(format!(
            "unsupported architecture '{}' (this build supports: nexus)",
            arch
        )));
    }

    let mut m = Model {
        gguf,
        tensors,
        path: path.to_string(),
        arch,
        n_layers: 0,
        hidden: 0,
        n_heads: 0,
        n_kv_heads: 0,
        head_dim: 0,
        vocab: 0,
        ffn: 0,
        ffn_pad: 0,
        n_experts: 0,
        n_experts_used: 0,
        moe_ffn: 0,
        moe_ffn_pad: 0,
        context_length: 0,
        eps: 0.0,
        rope_theta: 0.0,
        temperature_max: 0.0,
        scoring: Scoring::LensDot,
        key_lens: false,
        lens_gate: false,
        norm_offset: false,
        tie_embeddings: false,
        dense_equivalent: false,
        dense_layer: Vec::new(),
        layers: Vec::new(),
        embed: 0,
        final_norm: 0,
        lm_head: 0,
        n_dense_layers: 0,
        n_moe_layers: 0,
        kv_compress_dim: 0,
        kv_compress_mode: String::new(),
        kv_compress_quant: KvCompressQuant::None,
        kv_compress_hadamard: false,
        kv_compress_unit_norm: false,
        kv_share_group_size: 1,
        kv_compress_sink_tokens: 0,
        kv_compress_recent_tokens: 0,
        kv_compress_pool_stride: 1,
        ultra_kv_active: false,
        ced_enabled: false,
        ced_encoder_layers: 0,
        ced_share_global_kv: false,
        ced_value_lens: false,
    };

    m.n_layers = m.gguf.get_u32("nexus.block_count", 0) as i32;
    m.hidden = m.gguf.get_u32("nexus.embedding_length", 0) as i32;
    m.n_heads = m.gguf.get_u32("nexus.attention.head_count", 0) as i32;
    m.n_kv_heads = m
        .gguf
        .get_u32("nexus.attention.head_count_kv", m.n_heads as u32) as i32;
    m.head_dim = m.gguf.get_u32(
        "nexus.attention.head_dimension",
        if m.n_heads > 0 {
            (m.hidden / m.n_heads) as u32
        } else {
            0
        },
    ) as i32;
    m.ffn = m.gguf.get_u32("nexus.feed_forward_length", 0) as i32;
    m.context_length = m.gguf.get_u32("nexus.context_length", 4096) as i32;
    m.eps = m
        .gguf
        .get_f32("nexus.attention.layer_norm_rms_epsilon", 1e-6);
    m.rope_theta = m.gguf.get_f32("nexus.rope.freq_base", 10000.0);
    m.n_experts = m.gguf.get_u32("nexus.expert_count", 0) as i32;
    m.n_experts_used = m
        .gguf
        .get_u32("nexus.expert_used_count", m.n_experts as u32) as i32;
    m.moe_ffn = m.gguf.get_u32("nexus.expert_feed_forward_length", 0) as i32;
    m.ffn_pad = m.ffn;
    m.moe_ffn_pad = m.moe_ffn;
    m.temperature_max = m.gguf.get_f32("nexus.attention.temperature_max", 16.0);
    m.key_lens = m.gguf.get_bool("nexus.attention.key_lens", false);
    m.lens_gate = m.gguf.get_bool("nexus.attention.lens_gate", false);
    m.norm_offset = m.gguf.get_bool("nexus.norm_offset", false);
    m.tie_embeddings = m.gguf.get_bool("nexus.tie_embeddings", false);
    m.dense_equivalent = m.gguf.get_bool("nexus.moe.dense_equivalent", false);
    m.kv_compress_dim = m.gguf.get_u32("nexus.attention.kv_compress_dim", 0) as usize;
    m.kv_compress_mode = m.gguf.get_str("nexus.attention.kv_compress_mode", "latent");
    let qstr = std::env::var("NEXUS_KV_QUANT")
        .unwrap_or_else(|_| m.gguf.get_str("nexus.attention.kv_compress_quant", "none"));
    m.kv_compress_quant = KvCompressQuant::from_str_opt(&qstr);
    if std::env::var("NEXUS_KV_QUANT").is_ok() {
        m.kv_compress_mode = "direct".to_string();
        m.kv_compress_hadamard = std::env::var("NEXUS_KV_NO_HADAMARD").is_err();
    }
    m.kv_compress_hadamard = m.gguf.get_bool("nexus.attention.kv_compress_hadamard", false);
    m.kv_compress_unit_norm = m.gguf.get_bool("nexus.attention.kv_compress_unit_norm", false);
    m.kv_share_group_size = (m.gguf.get_u32("nexus.attention.kv_share_group_size", 1) as usize).max(1);
    m.kv_compress_sink_tokens = m.gguf.get_u32("nexus.attention.kv_compress_sink_tokens", 0) as usize;
    m.kv_compress_recent_tokens = m.gguf.get_u32("nexus.attention.kv_compress_recent_tokens", 0) as usize;
    m.kv_compress_pool_stride = (m.gguf.get_u32("nexus.attention.kv_compress_pool_stride", 1) as usize).max(1);
    m.ced_enabled = m.gguf.get_bool("nexus.ced.enabled", false);
    m.ced_encoder_layers = m.gguf.get_u32("nexus.ced.encoder_layers", 0) as usize;
    m.ced_share_global_kv = m.gguf.get_bool("nexus.ced.share_global_kv", false);
    m.ced_value_lens = m.gguf.get_bool("nexus.ced.value_lens", false);
    if let Ok(env_enc) = std::env::var("NEXUS_CED_ENCODER_LAYERS") {
        if let Ok(parsed) = env_enc.parse::<usize>() {
            if parsed > 0 && (parsed as i32) < m.n_layers {
                m.ced_enabled = true;
                m.ced_encoder_layers = parsed;
                m.ced_share_global_kv = true;
            }
        }
    }
    let scoring = m.gguf.get_str("nexus.attention.scoring", "lens_dot");
    m.scoring = match scoring.as_str() {
        "lens_dot" => Scoring::LensDot,
        "angular" => Scoring::Angular,
        "dot_product" | "qwen2" => Scoring::Dot,
        other => {
            return Err(NxError::format(format!(
                "unsupported nexus.attention.scoring '{}'",
                other
            )))
        }
    };

    if m.n_layers <= 0
        || m.n_layers > NX_MAX_LAYERS as i32
        || m.hidden <= 0
        || m.n_heads <= 0
        || m.n_kv_heads <= 0
        || m.head_dim <= 0
        || m.ffn <= 0
    {
        return Err(NxError::format("invalid model dimensions in GGUF metadata"));
    }
    if m.n_heads % m.n_kv_heads != 0 {
        return Err(NxError::format(format!(
            "head_count {} not divisible by head_count_kv {}",
            m.n_heads, m.n_kv_heads
        )));
    }
    if m.norm_offset {
        return Err(NxError::format("nexus.norm_offset=true is not supported"));
    }
    if m.n_experts < 0
        || m.n_experts > NX_MAX_EXPERTS as i32
        || m.n_experts_used < 0
        || m.n_experts_used > m.n_experts
    {
        return Err(NxError::format("invalid expert configuration"));
    }
    if m.n_experts > 0 && m.moe_ffn <= 0 {
        return Err(NxError::format("nexus.expert_feed_forward_length missing"));
    }

    let embed = find(&m, "model.embed_tokens.weight")
        .ok_or_else(|| NxError::format("missing tensor: model.embed_tokens.weight"))?;
    {
        let t = m.tensor(embed);
        if t.ndims != 2 || t.dims[0] as i32 != m.hidden {
            return Err(NxError::format(
                "model.embed_tokens.weight has unexpected shape",
            ));
        }
        m.vocab = t.dims[1] as i32;
    }
    m.embed = embed;

    m.final_norm = expect_tensor(&m, "model.norm.weight", 1, &[m.hidden as u64])?;

    if m.tie_embeddings {
        m.lm_head = m.embed;
    } else {
        let idx = find(&m, "lm_head.weight")
            .ok_or_else(|| NxError::format("lm_head.weight missing or has unexpected shape"))?;
        let t = m.tensor(idx);
        if !(t.ndims == 2 && t.dims[0] as i32 == m.hidden && t.dims[1] as i32 == m.vocab) {
            return Err(NxError::format(
                "lm_head.weight missing or has unexpected shape",
            ));
        }
        m.lm_head = idx;
    }

    m.dense_layer = vec![false; m.n_layers as usize];
    let dense_spec = m.gguf.get_str("nexus.moe.dense_layers", "");
    if m.n_experts > 0 {
        let count = parse_dense_layers(m.n_layers, &dense_spec, &mut m.dense_layer)?;
        m.n_dense_layers = count;
        m.n_moe_layers = m.n_layers - count;
    } else {
        for d in m.dense_layer.iter_mut() {
            *d = true;
        }
        m.n_dense_layers = m.n_layers;
        m.n_moe_layers = 0;
    }

    let n_layers = m.n_layers as usize;
    let mut layers = Vec::with_capacity(n_layers);
    for li in 0..n_layers {
        layers.push(resolve_layer(&mut m, li)?);
    }
    if std::env::var("NEXUS_NO_ULTRA_KV").is_err() {
        if m.kv_compress_mode == "direct" && m.kv_compress_quant != KvCompressQuant::None {
            m.ultra_kv_active = true;
        } else if m.kv_compress_dim > 0 {
            let group = m.kv_share_group_size.max(1);
            let all_ok = layers.iter().enumerate().all(|(li, l)| {
                let prod_ok = (li % group != 0) || l.kv_down.is_some();
                prod_ok && l.kv_up.is_some()
            });
            m.ultra_kv_active = all_ok;
        }
    }
    m.layers = layers;

    for t in &m.gguf.tensors {
        let dt = DType::from_u32(t.type_).unwrap_or(DType::F32);
        let block = dt.type_block();
        if block > 1 && (t.dims[0] % block as u64) != 0 {
            return Err(NxError::format(format!(
                "tensor '{}' row width {} is not a multiple of block {}",
                t.name, t.dims[0], block
            )));
        }
    }

    Ok(m)
}
