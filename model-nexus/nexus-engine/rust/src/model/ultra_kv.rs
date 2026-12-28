use crate::core::ops::{matmul_batch, rmsnorm, rope_apply, MatmulJob};
use crate::core::quant::dequantize_tensor;
use crate::core::simd as nsimd;
use crate::error::NxResult;
use crate::model::model::{KvCompressQuant, Model, Scoring};
use crate::platform::Pool;

const NORM_EPS: f32 = 1e-6;

const FP4_TABLE: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];
const FP4_BOUNDS: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];

const NF4_LEVELS: [f32; 16] = [
    -1.0,
    -0.6961928,
    -0.52507305,
    -0.3949175,
    -0.28444138,
    -0.18477343,
    -0.091050036,
    0.0,
    0.0795803,
    0.1609302,
    0.2461123,
    0.33791524,
    0.44070983,
    0.562617,
    0.72295684,
    1.0,
];
const NF4_BOUNDS: [f32; 15] = [
    -0.8480964,
    -0.6106329,
    -0.45999527,
    -0.33967945,
    -0.2346074,
    -0.13791174,
    -0.045525018,
    0.03979015,
    0.12025525,
    0.20352125,
    0.29201376,
    0.38931254,
    0.50166345,
    0.6427869,
    0.86147845,
];

const NF3_LEVELS: [f32; 8] = [
    -2.1519457, -1.3439093, -0.7560052, -0.2450942, 0.2450942, 0.7560052, 1.3439093, 2.1519457,
];
const NF3_BOUNDS: [f32; 7] = [
    -1.7479275, -1.0499573, -0.5005497, 0.0, 0.5005497, 1.0499573, 1.7479275,
];

const NF2_LEVELS: [f32; 4] = [-1.5104176, -0.45278, 0.45278, 1.5104176];
const NF2_BOUNDS: [f32; 3] = [-0.9815988, 0.0, 0.9815988];

const TERNARY_THRESHOLD: f32 = 0.6120032;
const TERNARY_ALPHA: f32 = 1.2240064;
const INT1_UNIT_SCALE: f32 = 0.79788456;

pub struct UltraKvLuts {
    ternary: [[f32; 5]; 256],
    nf2: [[f32; 4]; 256],
    int2: [[f32; 4]; 256],
    int1: [[f32; 8]; 256],
    nf4: [[f32; 2]; 256],
    fp4: [[f32; 2]; 256],
    int4: [[f32; 2]; 256],
}

impl UltraKvLuts {
    pub fn build() -> Self {
        let mut ternary = [[0.0f32; 5]; 256];
        let mut nf2 = [[0.0f32; 4]; 256];
        let mut int2 = [[0.0f32; 4]; 256];
        let mut int1 = [[0.0f32; 8]; 256];
        let mut nf4 = [[0.0f32; 2]; 256];
        let mut fp4 = [[0.0f32; 2]; 256];
        let mut int4 = [[0.0f32; 2]; 256];

        for b in 0..256usize {
            let mut rem = b;
            for k in 0..5 {
                let t = (rem % 3) as i32 - 1;
                rem /= 3;
                ternary[b][k] = (t as f32) * TERNARY_ALPHA;
            }
            for k in 0..4 {
                let idx = (b >> (6 - 2 * k)) & 0x03;
                nf2[b][k] = NF2_LEVELS[idx];
                int2[b][k] = (idx as f32) - 1.5;
            }
            for k in 0..8 {
                let bit = (b >> (7 - k)) & 1;
                int1[b][k] = if bit != 0 { 1.0 } else { -1.0 };
            }
            let hi = (b >> 4) & 0x0F;
            let lo = b & 0x0F;
            nf4[b][0] = NF4_LEVELS[hi];
            nf4[b][1] = NF4_LEVELS[lo];
            fp4[b][0] = FP4_TABLE[hi];
            fp4[b][1] = FP4_TABLE[lo];
            int4[b][0] = (hi as i32 - 8) as f32;
            int4[b][1] = (lo as i32 - 8) as f32;
        }
        Self {
            ternary,
            nf2,
            int2,
            int1,
            nf4,
            fp4,
            int4,
        }
    }
}

#[inline]
pub fn wht_inplace(x: &mut [f32]) {
    unsafe { nsimd::wht_f32(x.as_mut_ptr(), x.len()) };
}

#[inline]
fn unit_rms_inplace(x: &mut [f32], eps: f32) {
    let n = x.len();
    if n == 0 {
        return;
    }
    unsafe {
        let ss = nsimd::dot_f32(x.as_ptr(), x.as_ptr(), n);
        let inv = (ss / (n as f32) + eps).sqrt().recip();
        nsimd::vec_scale(x.as_mut_ptr(), inv, n);
    }
}

#[inline]
fn bucketize(val: f32, bounds: &[f32]) -> u8 {
    let mut idx = 0u8;
    for &b in bounds {
        if val >= b {
            idx += 1;
        } else {
            break;
        }
    }
    idx
}

#[inline]
pub fn stored_tokens_for_context(ctx: usize, sink: usize, recent: usize, stride: usize) -> usize {
    if recent == 0 || ctx <= sink + recent {
        return ctx;
    }
    let middle = ctx - sink - recent;
    if stride <= 1 {
        sink + recent
    } else {
        sink + (middle / stride) + (middle % stride) + recent
    }
}

pub fn quantize_slot(
    c_rot: &[f32],
    quant: KvCompressQuant,
    unit_norm: bool,
    dst_packed: &mut [u8],
) -> f32 {
    let dim = c_rot.len();
    match quant {
        KvCompressQuant::None => {
            for (i, &v) in c_rot.iter().enumerate() {
                let h = half_from_f32(v).to_le_bytes();
                dst_packed[2 * i] = h[0];
                dst_packed[2 * i + 1] = h[1];
            }
            1.0
        }
        KvCompressQuant::Int8 => {
            let scale = if unit_norm {
                3.0 / 127.0
            } else {
                let amax = c_rot.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                (amax / 127.0).max(NORM_EPS)
            };
            let inv = 1.0 / scale;
            for (i, &v) in c_rot.iter().enumerate() {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                dst_packed[i] = q as u8;
            }
            scale
        }
        KvCompressQuant::Int4 => {
            let scale = if unit_norm {
                3.0 / 7.0
            } else {
                let amax = c_rot.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                (amax / 7.0).max(NORM_EPS)
            };
            let inv = 1.0 / scale;
            let pairs = (dim + 1) / 2;
            for p in 0..pairs {
                let hi = ((c_rot[2 * p] * inv).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
                let lo = if 2 * p + 1 < dim {
                    ((c_rot[2 * p + 1] * inv).round().clamp(-7.0, 7.0) as i32 + 8) as u8
                } else {
                    8
                };
                dst_packed[p] = (hi << 4) | (lo & 0x0F);
            }
            scale
        }
        KvCompressQuant::Fp4 => {
            let scale = if unit_norm {
                3.0 / 6.0
            } else {
                let amax = c_rot.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                (amax / 6.0).max(NORM_EPS)
            };
            let inv = 1.0 / scale;
            let enc = |v: f32| -> u8 {
                let s = (v * inv).clamp(-6.0, 6.0);
                let sign = if s < 0.0 { 8u8 } else { 0u8 };
                let mag = bucketize(s.abs(), &FP4_BOUNDS);
                sign | mag
            };
            let pairs = (dim + 1) / 2;
            for p in 0..pairs {
                let hi = enc(c_rot[2 * p]);
                let lo = if 2 * p + 1 < dim { enc(c_rot[2 * p + 1]) } else { 0 };
                dst_packed[p] = (hi << 4) | lo;
            }
            scale
        }
        KvCompressQuant::Nf4 => {
            let scale = if unit_norm {
                3.0
            } else {
                c_rot.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(NORM_EPS)
            };
            let inv = 1.0 / scale;
            let enc = |v: f32| -> u8 { bucketize((v * inv).clamp(-1.0, 1.0), &NF4_BOUNDS) };
            let pairs = (dim + 1) / 2;
            for p in 0..pairs {
                let hi = enc(c_rot[2 * p]);
                let lo = if 2 * p + 1 < dim { enc(c_rot[2 * p + 1]) } else { 7 };
                dst_packed[p] = (hi << 4) | lo;
            }
            scale
        }
        KvCompressQuant::Nf3 => {
            let scale = if unit_norm {
                1.0
            } else {
                let ms = c_rot.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
                ms.sqrt().max(NORM_EPS)
            };
            let inv = 1.0 / scale;
            let groups = (dim + 7) / 8;
            let nbytes = dst_packed.len();
            for g in 0..groups {
                let mut q = [4u8; 8];
                for k in 0..8 {
                    let idx = g * 8 + k;
                    if idx < dim {
                        q[k] = bucketize(c_rot[idx] * inv, &NF3_BOUNDS);
                    }
                }
                let b0 = (q[0] << 5) | (q[1] << 2) | (q[2] >> 1);
                let b1 = ((q[2] & 1) << 7) | (q[3] << 4) | (q[4] << 1) | (q[5] >> 2);
                let b2 = ((q[5] & 3) << 6) | (q[6] << 3) | q[7];
                let base = g * 3;
                if base < nbytes {
                    dst_packed[base] = b0;
                }
                if base + 1 < nbytes {
                    dst_packed[base + 1] = b1;
                }
                if base + 2 < nbytes {
                    dst_packed[base + 2] = b2;
                }
            }
            scale
        }
        KvCompressQuant::Int2 => {
            let scale = if unit_norm {
                1.0
            } else {
                let ms = c_rot.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
                ms.sqrt().max(NORM_EPS)
            };
            let inv = 1.0 / scale;
            let quads = (dim + 3) / 4;
            for q in 0..quads {
                let mut b = 0u8;
                for k in 0..4 {
                    let idx = q * 4 + k;
                    let code = if idx < dim {
                        (c_rot[idx] * inv + 1.5).round().clamp(0.0, 3.0) as u8
                    } else {
                        1
                    };
                    b |= code << (6 - 2 * k);
                }
                dst_packed[q] = b;
            }
            scale
        }
        KvCompressQuant::Nf2 => {
            let scale = if unit_norm {
                1.0
            } else {
                let ms = c_rot.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
                ms.sqrt().max(NORM_EPS)
            };
            let inv = 1.0 / scale;
            let quads = (dim + 3) / 4;
            for q in 0..quads {
                let mut b = 0u8;
                for k in 0..4 {
                    let idx = q * 4 + k;
                    let code = if idx < dim {
                        bucketize(c_rot[idx] * inv, &NF2_BOUNDS)
                    } else {
                        1
                    };
                    b |= code << (6 - 2 * k);
                }
                dst_packed[q] = b;
            }
            scale
        }
        KvCompressQuant::Ternary => {
            let scale = if unit_norm {
                1.0
            } else {
                let ms = c_rot.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
                ms.sqrt().max(NORM_EPS)
            };
            let inv = 1.0 / scale;
            let groups = (dim + 4) / 5;
            for g in 0..groups {
                let mut acc = 0u8;
                let mut mult = 1u8;
                for k in 0..5 {
                    let idx = g * 5 + k;
                    let t = if idx < dim {
                        let s = c_rot[idx] * inv;
                        if s > TERNARY_THRESHOLD {
                            2u8
                        } else if s < -TERNARY_THRESHOLD {
                            0u8
                        } else {
                            1u8
                        }
                    } else {
                        1u8
                    };
                    acc += t * mult;
                    mult = mult.saturating_mul(3);
                }
                dst_packed[g] = acc;
            }
            scale
        }
        KvCompressQuant::Int1 => {
            let scale = if unit_norm {
                INT1_UNIT_SCALE
            } else {
                let l1 = c_rot.iter().map(|&v| v.abs()).sum::<f32>() / (dim as f32);
                l1.max(NORM_EPS)
            };
            let octs = (dim + 7) / 8;
            for o in 0..octs {
                let mut b = 0u8;
                for k in 0..8 {
                    let idx = o * 8 + k;
                    if idx < dim && c_rot[idx] >= 0.0 {
                        b |= 1u8 << (7 - k);
                    }
                }
                dst_packed[o] = b;
            }
            scale
        }
    }
}

#[inline]
pub fn dequantize_slot(
    src_packed: &[u8],
    scale_opt: Option<f32>,
    quant: KvCompressQuant,
    luts: &UltraKvLuts,
    dst: &mut [f32],
) {
    let dim = dst.len();
    match quant {
        KvCompressQuant::None => {
            for i in 0..dim {
                let bits = u16::from_le_bytes([src_packed[2 * i], src_packed[2 * i + 1]]);
                dst[i] = f32_from_half(bits);
            }
        }
        KvCompressQuant::Int8 => {
            let s = scale_opt.unwrap_or(3.0 / 127.0);
            for i in 0..dim {
                dst[i] = (src_packed[i] as i8 as f32) * s;
            }
        }
        KvCompressQuant::Int4 => {
            let s = scale_opt.unwrap_or(3.0 / 7.0);
            let mut i = 0;
            for &b in src_packed {
                let v = &luts.int4[b as usize];
                if i < dim {
                    dst[i] = v[0] * s;
                    i += 1;
                }
                if i < dim {
                    dst[i] = v[1] * s;
                    i += 1;
                }
            }
        }
        KvCompressQuant::Fp4 => {
            let s = scale_opt.unwrap_or(3.0 / 6.0);
            let mut i = 0;
            for &b in src_packed {
                let v = &luts.fp4[b as usize];
                if i < dim {
                    dst[i] = v[0] * s;
                    i += 1;
                }
                if i < dim {
                    dst[i] = v[1] * s;
                    i += 1;
                }
            }
        }
        KvCompressQuant::Nf4 => {
            let s = scale_opt.unwrap_or(3.0);
            let mut i = 0;
            for &b in src_packed {
                let v = &luts.nf4[b as usize];
                if i < dim {
                    dst[i] = v[0] * s;
                    i += 1;
                }
                if i < dim {
                    dst[i] = v[1] * s;
                    i += 1;
                }
            }
        }
        KvCompressQuant::Nf3 => {
            let s = scale_opt.unwrap_or(1.0);
            let groups = (dim + 7) / 8;
            let nbytes = src_packed.len();
            let mut i = 0;
            for g in 0..groups {
                let base = g * 3;
                let b0 = if base < nbytes { src_packed[base] } else { 0 };
                let b1 = if base + 1 < nbytes { src_packed[base + 1] } else { 0 };
                let b2 = if base + 2 < nbytes { src_packed[base + 2] } else { 0 };
                let q = [
                    (b0 >> 5) & 7,
                    (b0 >> 2) & 7,
                    ((b0 & 3) << 1) | ((b1 >> 7) & 1),
                    (b1 >> 4) & 7,
                    (b1 >> 1) & 7,
                    ((b1 & 1) << 2) | ((b2 >> 6) & 3),
                    (b2 >> 3) & 7,
                    b2 & 7,
                ];
                for &code in &q {
                    if i < dim {
                        dst[i] = NF3_LEVELS[code as usize] * s;
                        i += 1;
                    }
                }
            }
        }
        KvCompressQuant::Int2 => {
            let s = scale_opt.unwrap_or(1.0);
            let mut i = 0;
            for &b in src_packed {
                let v = &luts.int2[b as usize];
                for &val in v {
                    if i < dim {
                        dst[i] = val * s;
                        i += 1;
                    }
                }
            }
        }
        KvCompressQuant::Nf2 => {
            let s = scale_opt.unwrap_or(1.0);
            let mut i = 0;
            for &b in src_packed {
                let v = &luts.nf2[b as usize];
                for &val in v {
                    if i < dim {
                        dst[i] = val * s;
                        i += 1;
                    }
                }
            }
        }
        KvCompressQuant::Ternary => {
            let s = scale_opt.unwrap_or(1.0);
            let mut i = 0;
            if s == 1.0 {
                for &b in src_packed {
                    let v = &luts.ternary[b as usize];
                    let rem = dim - i;
                    if rem >= 5 {
                        dst[i..i + 5].copy_from_slice(v);
                        i += 5;
                    } else {
                        dst[i..i + rem].copy_from_slice(&v[..rem]);
                        break;
                    }
                }
            } else {
                for &b in src_packed {
                    let v = &luts.ternary[b as usize];
                    for &val in v {
                        if i < dim {
                            dst[i] = val * s;
                            i += 1;
                        }
                    }
                }
            }
        }
        KvCompressQuant::Int1 => {
            let s = scale_opt.unwrap_or(INT1_UNIT_SCALE);
            let mut i = 0;
            for &b in src_packed {
                let v = &luts.int1[b as usize];
                for &val in v {
                    if i < dim {
                        dst[i] = val * s;
                        i += 1;
                    }
                }
            }
        }
    }
}

#[inline]
fn half_from_f32(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x7FFFFF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

#[inline]
fn f32_from_half(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F800000 | (mant << 13))
    } else {
        let f_exp = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    }
}

pub struct UltraKvState {
    pub d_c: usize,
    pub quant: KvCompressQuant,
    pub hadamard: bool,
    pub unit_norm: bool,
    pub group_size: usize,
    pub ced_encoder_layers: usize,
    pub n_producers: usize,
    pub sink_tokens: usize,
    pub recent_tokens: usize,
    pub pool_stride: usize,
    pub packed_bytes: usize,
    pub has_scales: bool,
    pub max_slots: usize,
    pub n_lanes: usize,

    pub packed: Vec<u8>,
    pub scales: Vec<u16>,
    pub slot_pos: Vec<i32>,
    pub stored_len: Vec<usize>,
    pub seen_len: Vec<usize>,
    pub compacted_lands: Vec<usize>,

    pub w_uk_h: Vec<f32>,
    pub w_uv_h: Vec<f32>,
    pub b_k: Vec<f32>,
    pub b_v: Vec<f32>,
    pub w_norm: Vec<f32>,

    pub rope_tab_len: usize,
    pub rope_cos_tab: Vec<f32>,
    pub rope_sin_tab: Vec<f32>,

    pub luts: UltraKvLuts,
    pub latent_buf: Vec<f32>,
    pub split_m: Vec<f32>,
    pub split_l: Vec<f32>,
    pub split_o: Vec<f32>,
}

impl UltraKvState {
    pub fn new(m: &Model, ctx: usize, n_lanes: usize, max_batch: usize) -> NxResult<Self> {
        let d_c = m.kv_compress_dim;
        let quant = m.kv_compress_quant;
        let hadamard = m.kv_compress_hadamard;
        let unit_norm = m.kv_compress_unit_norm;
        let group_size = m.kv_share_group_size.max(1);
        let full_layers = m.n_layers as usize;
        let ced_encoder_layers =
            if m.ced_enabled && m.ced_encoder_layers > 0 && m.ced_encoder_layers < full_layers {
                m.ced_encoder_layers
            } else {
                0
            };
        let n_layers = if ced_encoder_layers > 0 {
            ced_encoder_layers
        } else {
            full_layers
        };
        let ced_encoder_layers = if m.ced_enabled && m.ced_encoder_layers > 0 && m.ced_encoder_layers < n_layers {
            m.ced_encoder_layers
        } else {
            0
        };
        let active_producer_layers = if ced_encoder_layers > 0 {
            ced_encoder_layers
        } else {
            n_layers
        };
        let n_producers = (active_producer_layers + group_size - 1) / group_size;
        let sink_tokens = m.kv_compress_sink_tokens;
        let recent_tokens = m.kv_compress_recent_tokens;
        let pool_stride = m.kv_compress_pool_stride.max(1);
        let packed_bytes = quant.packed_bytes(d_c);
        let has_scales = !unit_norm && quant != KvCompressQuant::None;
        let max_slots =
            stored_tokens_for_context(ctx, sink_tokens, recent_tokens, pool_stride) + pool_stride + 1;

        let total_slots = n_lanes * n_producers * max_slots;
        let packed = vec![0u8; total_slots * packed_bytes];
        let scales = if has_scales {
            vec![0u16; total_slots]
        } else {
            Vec::new()
        };
        let slot_pos = vec![0i32; total_slots];
        let stored_len = vec![0usize; n_lanes * n_producers];
        let seen_len = vec![0usize; n_lanes * n_producers];

        let kv_dim = m.n_kv_heads as usize * m.head_dim as usize;
        let mut w_uk_h = vec![0.0f32; n_layers * kv_dim * d_c];
        let mut w_uv_h = vec![0.0f32; n_layers * kv_dim * d_c];
        let mut b_k = vec![0.0f32; n_layers * kv_dim];
        let mut b_v = vec![0.0f32; n_layers * kv_dim];
        let mut w_norm = if !unit_norm {
            vec![1.0f32; n_producers * d_c]
        } else {
            Vec::new()
        };

        let mut tmp_up = vec![0.0f32; 2 * kv_dim * d_c];
        let mut tmp_bias = vec![0.0f32; 2 * kv_dim];
        let mut tmp_norm = vec![0.0f32; d_c];

        for li in 0..n_layers {
            let l = &m.layers[li];
            let up_idx = l.kv_up.expect("ultra_kv_active requires kv_up");
            unsafe {
                dequantize_tensor(m.tensor(up_idx), tmp_up.as_mut_ptr());
            }
            let uk_dst = &mut w_uk_h[li * kv_dim * d_c..(li + 1) * kv_dim * d_c];
            let uv_dst = &mut w_uv_h[li * kv_dim * d_c..(li + 1) * kv_dim * d_c];
            uk_dst.copy_from_slice(&tmp_up[..kv_dim * d_c]);
            uv_dst.copy_from_slice(&tmp_up[kv_dim * d_c..2 * kv_dim * d_c]);
            if hadamard {
                for row in uk_dst.chunks_exact_mut(d_c) {
                    wht_inplace(row);
                }
                for row in uv_dst.chunks_exact_mut(d_c) {
                    wht_inplace(row);
                }
            }
            if let Some(bi) = l.kv_up_bias {
                unsafe {
                    dequantize_tensor(m.tensor(bi), tmp_bias.as_mut_ptr());
                }
                b_k[li * kv_dim..(li + 1) * kv_dim].copy_from_slice(&tmp_bias[..kv_dim]);
                b_v[li * kv_dim..(li + 1) * kv_dim].copy_from_slice(&tmp_bias[kv_dim..2 * kv_dim]);
            } else {
                unsafe {
                    dequantize_tensor(m.tensor(l.bk), b_k[li * kv_dim..].as_mut_ptr());
                    dequantize_tensor(m.tensor(l.bv), b_v[li * kv_dim..].as_mut_ptr());
                }
            }
            if !unit_norm && li % group_size == 0 && (ced_encoder_layers == 0 || li < ced_encoder_layers) {
                let prod = li / group_size;
                if let Some(ni) = l.kv_compress_norm {
                    unsafe {
                        dequantize_tensor(m.tensor(ni), tmp_norm.as_mut_ptr());
                    }
                    w_norm[prod * d_c..(prod + 1) * d_c].copy_from_slice(&tmp_norm);
                }
            }
        }

        let hd = m.head_dim as usize;
        let rope_half = hd / 2;
        let rope_tab_len = ctx.min(16384);
        let mut rope_cos_tab = vec![0.0f32; rope_tab_len * rope_half];
        let mut rope_sin_tab = vec![0.0f32; rope_tab_len * rope_half];
        let mut inv_freq = vec![0.0f32; rope_half];
        for i in 0..rope_half {
            inv_freq[i] = m.rope_theta.powf(-(2.0 * i as f32) / (hd as f32));
        }
        for p in 0..rope_tab_len {
            let fp = p as f32;
            let base = p * rope_half;
            for i in 0..rope_half {
                let (sn, cs) = (fp * inv_freq[i]).sin_cos();
                rope_cos_tab[base + i] = cs;
                rope_sin_tab[base + i] = sn;
            }
        }

        Ok(Self {
            d_c,
            quant,
            hadamard,
            unit_norm,
            group_size,
            ced_encoder_layers,
            n_producers,
            sink_tokens,
            recent_tokens,
            pool_stride,
            packed_bytes,
            has_scales,
            max_slots,
            n_lanes,
            packed,
            scales,
            slot_pos,
            stored_len,
            seen_len,
            compacted_lands: vec![0usize; n_lanes * n_producers],
            w_uk_h,
            w_uv_h,
            b_k,
            b_v,
            w_norm,
            rope_tab_len,
            rope_cos_tab,
            rope_sin_tab,
            luts: UltraKvLuts::build(),
            latent_buf: vec![0.0f32; max_batch * d_c],
            split_m: vec![f32::NEG_INFINITY; m.n_heads as usize * 4],
            split_l: vec![0.0f32; m.n_heads as usize * 4],
            split_o: vec![0.0f32; m.n_heads as usize * 4 * d_c],
        })
    }

    pub fn reset(&mut self) {
        self.stored_len.fill(0);
        self.seen_len.fill(0);
        self.compacted_lands.fill(0);
    }

    pub fn can_truncate_cleanly(&self, keep_tokens: usize) -> bool {
        if keep_tokens == 0 {
            return true;
        }
        for prod in 0..self.n_producers {
            if self.pool_stride <= 1 {
                if self.recent_tokens > 0
                    && self.seen_len[prod] > self.sink_tokens + self.recent_tokens
                {
                    return false;
                }
            } else if self.compacted_lands[prod] > 0 {
                let compacted_end = self.sink_tokens + self.compacted_lands[prod] * self.pool_stride;
                if keep_tokens < compacted_end {
                    return false;
                }
            }
        }
        true
    }

    pub fn truncate(&mut self, keep_tokens: usize) {
        if keep_tokens == 0 {
            self.reset();
            return;
        }
        for lane in 0..self.n_lanes {
            for prod in 0..self.n_producers {
                let lp = lane * self.n_producers + prod;
                if self.seen_len[lp] > keep_tokens {
                    let base = lp * self.max_slots;
                    let cur = self.stored_len[lp];
                    let mut new_len = 0;
                    while new_len < cur && (self.slot_pos[base + new_len] as usize) < keep_tokens {
                        new_len += 1;
                    }
                    self.stored_len[lp] = new_len;
                    self.seen_len[lp] = keep_tokens;
                }
            }
        }
    }

    #[inline]
    pub fn is_producer_layer(&self, li: usize) -> bool {
        if self.ced_encoder_layers > 0 && li >= self.ced_encoder_layers {
            return false;
        }
        li % self.group_size == 0
    }

    #[inline]
    pub fn producer_for_layer(&self, li: usize) -> usize {
        if self.ced_encoder_layers > 0 && li >= self.ced_encoder_layers {
            (self.ced_encoder_layers - 1) / self.group_size
        } else {
            li / self.group_size
        }
    }

    #[inline]
    pub fn kv_layer_for(&self, li: usize) -> usize {
        if self.ced_encoder_layers > 0 && li >= self.ced_encoder_layers {
            self.ced_encoder_layers - 1
        } else {
            li
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.packed.len() + self.scales.len() * 2
    }

    pub unsafe fn project_q_and_produce(
        &mut self,
        m: &Model,
        li: usize,
        xn: *const f32,
        bq: *const f32,
        q_out: *mut f32,
        n_tokens: usize,
        pos: *const i32,
        lane: *const u8,
        pool: &Option<Pool>,
    ) {
        let wq = *m.tensor(m.layers[li].wq);
        if !self.is_producer_layer(li) {
            crate::core::ops::matmul_add_bias(&wq, xn, bq, n_tokens, q_out, pool);
            return;
        }
        let prod = self.producer_for_layer(li);
        let down_idx = m.layers[li].kv_down.expect("producer requires kv_down");
        let w_down = *m.tensor(down_idx);
        let d_c = self.d_c;
        if self.latent_buf.len() < n_tokens * d_c {
            self.latent_buf.resize(n_tokens * d_c, 0.0);
        }
        let jobs = [
            MatmulJob {
                w: wq,
                x: xn,
                n_tokens,
                y: q_out,
                bias: bq,
            },
            MatmulJob {
                w: w_down,
                x: xn,
                n_tokens,
                y: self.latent_buf.as_mut_ptr(),
                bias: std::ptr::null(),
            },
        ];
        matmul_batch(&jobs, pool);

        let mut tmp_normed = [0.0f32; 512];
        for t in 0..n_tokens {
            let ln = *lane.add(t) as usize;
            let p = *pos.add(t);
            let lp = ln * self.n_producers + prod;
            let row = &mut self.latent_buf[t * d_c..(t + 1) * d_c];
            if self.unit_norm {
                unit_rms_inplace(row, m.eps);
            } else {
                let wn = self.w_norm.as_ptr().add(prod * d_c);
                rmsnorm(tmp_normed.as_mut_ptr(), row.as_ptr(), wn, d_c, m.eps);
                row.copy_from_slice(&tmp_normed[..d_c]);
            }
            if self.hadamard {
                wht_inplace(row);
            }

            let base_slot = lp * self.max_slots;
            let cur_len = self.stored_len[lp];
            let prev_seen = self.seen_len[lp];
            let write_idx = if cur_len < self.max_slots {
                cur_len
            } else {
                self.max_slots - 1
            };
            let byte_off = (base_slot + write_idx) * self.packed_bytes;
            let scale = quantize_slot(
                row,
                self.quant,
                self.unit_norm,
                &mut self.packed[byte_off..byte_off + self.packed_bytes],
            );
            if self.has_scales {
                self.scales[base_slot + write_idx] = half_from_f32(scale);
            }
            self.slot_pos[base_slot + write_idx] = p;
            self.stored_len[lp] = write_idx + 1;
            let curr_seen = (p as usize + 1).max(prev_seen + 1);
            self.seen_len[lp] = curr_seen;

            if self.recent_tokens > 0 {
                self.compact_temporal(lp, prev_seen, curr_seen, m.eps);
            }
        }
    }

    fn compact_temporal(&mut self, lp: usize, prev_seen: usize, curr_seen: usize, eps: f32) {
        let recent = self.recent_tokens;
        let sink = self.sink_tokens;
        let stride = self.pool_stride;
        let base_slot = lp * self.max_slots;
        let cur_len = self.stored_len[lp];

        if stride <= 1 {
            let max_len = sink + recent;
            if cur_len <= max_len {
                return;
            }
            let drop = cur_len - max_len;
            let src_start = sink + drop;
            let keep_tail = cur_len - src_start;
            let pb = self.packed_bytes;
            self.packed.copy_within(
                (base_slot + src_start) * pb..(base_slot + cur_len) * pb,
                (base_slot + sink) * pb,
            );
            if self.has_scales {
                self.scales
                    .copy_within(base_slot + src_start..base_slot + cur_len, base_slot + sink);
            }
            self.slot_pos
                .copy_within(base_slot + src_start..base_slot + cur_len, base_slot + sink);
            self.stored_len[lp] = sink + keep_tail;
            return;
        }

        let _ = prev_seen;
        let curr_m = curr_seen.saturating_sub(sink + recent);
        let prev_land = self.compacted_lands[lp];
        let curr_land = curr_m / stride;
        let new_land = curr_land.saturating_sub(prev_land);
        if new_land == 0 {
            return;
        }
        let pool_start = sink + prev_land;
        let pool_end = pool_start + new_land * stride;
        if pool_end > cur_len {
            return;
        }

        let d_c = self.d_c;
        let pb = self.packed_bytes;
        let mut acc = vec![0.0f32; d_c];
        let mut dec = vec![0.0f32; d_c];
        let inv_stride = 1.0 / (stride as f32);

        for k in 0..new_land {
            acc.fill(0.0);
            let s0 = pool_start + k * stride;
            for j in 0..stride {
                let slot = base_slot + s0 + j;
                let sc = if self.has_scales {
                    Some(f32_from_half(self.scales[slot]))
                } else {
                    None
                };
                dequantize_slot(
                    &self.packed[slot * pb..(slot + 1) * pb],
                    sc,
                    self.quant,
                    &self.luts,
                    &mut dec,
                );
                for c in 0..d_c {
                    acc[c] += dec[c];
                }
            }
            for c in 0..d_c {
                acc[c] *= inv_stride;
            }
            if self.unit_norm {
                unit_rms_inplace(&mut acc, eps);
            }
            let dst_slot = base_slot + pool_start + k;
            let sc = quantize_slot(
                &acc,
                self.quant,
                self.unit_norm,
                &mut self.packed[dst_slot * pb..(dst_slot + 1) * pb],
            );
            if self.has_scales {
                self.scales[dst_slot] = half_from_f32(sc);
            }
            let mid_pos = self.slot_pos[base_slot + s0 + (stride - 1) / 2];
            self.slot_pos[dst_slot] = mid_pos;
        }

        let tail_src = pool_end;
        let tail_dst = pool_start + new_land;
        let tail_len = cur_len - tail_src;
        if tail_len > 0 {
            self.packed.copy_within(
                (base_slot + tail_src) * pb..(base_slot + cur_len) * pb,
                (base_slot + tail_dst) * pb,
            );
            if self.has_scales {
                self.scales
                    .copy_within(base_slot + tail_src..base_slot + cur_len, base_slot + tail_dst);
            }
            self.slot_pos
                .copy_within(base_slot + tail_src..base_slot + cur_len, base_slot + tail_dst);
        }
        self.stored_len[lp] = tail_dst + tail_len;
        self.compacted_lands[lp] = prev_land + new_land;
    }
}

#[inline(always)]
unsafe fn gemv_bias_4x(
    w: *const f32,
    x: *const f32,
    bias: *const f32,
    rows: usize,
    cols: usize,
    out: *mut f32,
) {
    let mut r = 0;
    while r + 4 <= rows {
        let s0 = nsimd::dot_f32(w.add(r * cols), x, cols) + *bias.add(r);
        let s1 = nsimd::dot_f32(w.add((r + 1) * cols), x, cols) + *bias.add(r + 1);
        let s2 = nsimd::dot_f32(w.add((r + 2) * cols), x, cols) + *bias.add(r + 2);
        let s3 = nsimd::dot_f32(w.add((r + 3) * cols), x, cols) + *bias.add(r + 3);
        *out.add(r) = s0;
        *out.add(r + 1) = s1;
        *out.add(r + 2) = s2;
        *out.add(r + 3) = s3;
        r += 4;
    }
    while r < rows {
        *out.add(r) = nsimd::dot_f32(w.add(r * cols), x, cols) + *bias.add(r);
        r += 1;
    }
}

struct UltraAttnJob {
    ukv: *const UltraKvState,
    li: usize,
    n_tokens: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scoring: Scoring,
    scale: f32,
    window: i32,
    recency_rate: f32,
    pos: *const i32,
    lane: *const u8,
    q: *const f32,
    out: *mut f32,
    rope_inv_freq: *const f32,
}

#[inline(always)]
unsafe fn gemv_bias_4slots(
    w: *const f32,
    c0: *const f32,
    c1: *const f32,
    c2: *const f32,
    c3: *const f32,
    bias: *const f32,
    rows: usize,
    cols: usize,
    k0: *mut f32,
    k1: *mut f32,
    k2: *mut f32,
    k3: *mut f32,
) {
    for r in 0..rows {
        let row = w.add(r * cols);
        let b = *bias.add(r);
        *k0.add(r) = nsimd::dot_f32(row, c0, cols) + b;
        *k1.add(r) = nsimd::dot_f32(row, c1, cols) + b;
        *k2.add(r) = nsimd::dot_f32(row, c2, cols) + b;
        *k3.add(r) = nsimd::dot_f32(row, c3, cols) + b;
    }
}

#[inline(always)]
unsafe fn finish_k_and_update(
    a: &UltraAttnJob,
    ukv: &UltraKvState,
    t: usize,
    kvh: usize,
    q_pos: i32,
    k_pos: i32,
    c_hat: &[f32],
    k_vec: &mut [f32],
    cos_buf: &mut [f32],
    sin_buf: &mut [f32],
    m_arr: &mut [f32],
    l_arr: &mut [f32],
    o_lat: &mut [f32],
) {
    let hd = a.head_dim;
    let d_c = ukv.d_c;
    let group = a.n_heads / a.n_kv_heads;
    let qdim = a.n_heads * hd;
    let rope_half = hd / 2;

    if a.scoring == Scoring::Angular {
        let ss = nsimd::dot_f32(k_vec.as_ptr(), k_vec.as_ptr(), hd);
        let inv = ss.sqrt().max(NORM_EPS).recip();
        for v in k_vec.iter_mut() {
            *v *= inv;
        }
    }
    let kp = k_pos as usize;
    if kp < ukv.rope_tab_len {
        let off = kp * rope_half;
        rope_apply(
            k_vec.as_mut_ptr(),
            hd,
            ukv.rope_cos_tab.as_ptr().add(off),
            ukv.rope_sin_tab.as_ptr().add(off),
        );
    } else {
        let fp = k_pos as f32;
        for i in 0..rope_half {
            let ang = fp * *a.rope_inv_freq.add(i);
            let (sn, cs) = ang.sin_cos();
            cos_buf[i] = cs;
            sin_buf[i] = sn;
        }
        rope_apply(k_vec.as_mut_ptr(), hd, cos_buf.as_ptr(), sin_buf.as_ptr());
    }
    let recency_pen = if a.recency_rate > 0.0 {
        a.recency_rate * ((q_pos - k_pos) as f32 + 1.0).ln()
    } else {
        0.0
    };
    for g in 0..group {
        let qh = kvh * group + g;
        let q_ptr = a.q.add(t * qdim + qh * hd);
        let score = nsimd::dot_f32(q_ptr, k_vec.as_ptr(), hd) * a.scale - recency_pen;
        let old_m = m_arr[g];
        let new_m = if score > old_m { score } else { old_m };
        let alpha = if old_m.is_finite() {
            (old_m - new_m).exp()
        } else {
            0.0
        };
        let w = (score - new_m).exp();
        l_arr[g] = l_arr[g] * alpha + w;
        let ol = &mut o_lat[g * d_c..(g + 1) * d_c];
        if alpha == 0.0 {
            for c in 0..d_c {
                ol[c] = w * c_hat[c];
            }
        } else {
            for c in 0..d_c {
                ol[c] = ol[c] * alpha + w * c_hat[c];
            }
        }
        m_arr[g] = new_m;
    }
}

#[inline(always)]
unsafe fn scan_slot_range_4x(
    a: &UltraAttnJob,
    ukv: &UltraKvState,
    t: usize,
    kvh: usize,
    q_pos: i32,
    base_slot: usize,
    s_start: usize,
    s_end: usize,
    w_uk_h: *const f32,
    b_k_h: *const f32,
    m_arr: &mut [f32],
    l_arr: &mut [f32],
    o_lat: &mut [f32],
) {
    let hd = a.head_dim;
    let d_c = ukv.d_c;
    let pb = ukv.packed_bytes;
    let mut c_buf = [[0.0f32; 256]; 4];
    let mut k_buf = [[0.0f32; 256]; 4];
    let mut k_pos_b = [0i32; 4];
    let mut cos_buf = [0.0f32; 256];
    let mut sin_buf = [0.0f32; 256];

    let mut b_len = 0usize;
    for s in s_start..s_end {
        let slot = base_slot + s;
        let k_pos = ukv.slot_pos[slot];
        if k_pos > q_pos {
            continue;
        }
        if a.window > 0 && q_pos - k_pos > a.window {
            continue;
        }
        let sc = if ukv.has_scales {
            Some(f32_from_half(ukv.scales[slot]))
        } else {
            None
        };
        dequantize_slot(
            &ukv.packed[slot * pb..(slot + 1) * pb],
            sc,
            ukv.quant,
            &ukv.luts,
            &mut c_buf[b_len][..d_c],
        );
        k_pos_b[b_len] = k_pos;
        b_len += 1;
        if b_len == 4 {
            gemv_bias_4slots(
                w_uk_h,
                c_buf[0].as_ptr(),
                c_buf[1].as_ptr(),
                c_buf[2].as_ptr(),
                c_buf[3].as_ptr(),
                b_k_h,
                hd,
                d_c,
                k_buf[0].as_mut_ptr(),
                k_buf[1].as_mut_ptr(),
                k_buf[2].as_mut_ptr(),
                k_buf[3].as_mut_ptr(),
            );
            for j in 0..4 {
                finish_k_and_update(
                    a,
                    ukv,
                    t,
                    kvh,
                    q_pos,
                    k_pos_b[j],
                    &c_buf[j][..d_c],
                    &mut k_buf[j][..hd],
                    &mut cos_buf,
                    &mut sin_buf,
                    m_arr,
                    l_arr,
                    o_lat,
                );
            }
            b_len = 0;
        }
    }
    for j in 0..b_len {
        gemv_bias_4x(
            w_uk_h,
            c_buf[j].as_ptr(),
            b_k_h,
            hd,
            d_c,
            k_buf[j].as_mut_ptr(),
        );
        finish_k_and_update(
            a,
            ukv,
            t,
            kvh,
            q_pos,
            k_pos_b[j],
            &c_buf[j][..d_c],
            &mut k_buf[j][..hd],
            &mut cos_buf,
            &mut sin_buf,
            m_arr,
            l_arr,
            o_lat,
        );
    }
}

unsafe fn ultra_attn_worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const UltraAttnJob);
    let ukv = &*a.ukv;
    let total_tasks = a.n_tokens * a.n_kv_heads;
    let group = a.n_heads / a.n_kv_heads;
    let hd = a.head_dim;
    let d_c = ukv.d_c;
    let kv_dim = a.n_kv_heads * hd;
    let qdim = a.n_heads * hd;
    let prod = ukv.producer_for_layer(a.li);

    let w_uk_layer = ukv.w_uk_h.as_ptr().add(a.li * kv_dim * d_c);
    let w_uv_layer = ukv.w_uv_h.as_ptr().add(a.li * kv_dim * d_c);
    let b_k_layer = ukv.b_k.as_ptr().add(a.li * kv_dim);
    let b_v_layer = ukv.b_v.as_ptr().add(a.li * kv_dim);

    let mut m_arr = [f32::NEG_INFINITY; 32];
    let mut l_arr = [0.0f32; 32];
    let mut o_lat = [0.0f32; 32 * 128];

    let mut task = tid;
    while task < total_tasks {
        let t = task / a.n_kv_heads;
        let kvh = task % a.n_kv_heads;
        let q_pos = *a.pos.add(t);
        let ln = *a.lane.add(t) as usize;
        let lp = ln * ukv.n_producers + prod;
        let n_slots = ukv.stored_len[lp];
        let base_slot = lp * ukv.max_slots;

        let w_uk_h = w_uk_layer.add(kvh * hd * d_c);
        let w_uv_h = w_uv_layer.add(kvh * hd * d_c);
        let b_k_h = b_k_layer.add(kvh * hd);
        let b_v_h = b_v_layer.add(kvh * hd);

        for g in 0..group {
            m_arr[g] = f32::NEG_INFINITY;
            l_arr[g] = 0.0;
        }
        o_lat[..group * d_c].fill(0.0);

        scan_slot_range_4x(
            a,
            ukv,
            t,
            kvh,
            q_pos,
            base_slot,
            0,
            n_slots,
            w_uk_h,
            b_k_h,
            &mut m_arr[..group],
            &mut l_arr[..group],
            &mut o_lat[..group * d_c],
        );

        for g in 0..group {
            let qh = kvh * group + g;
            let dst = a.out.add(t * qdim + qh * hd);
            let denom = l_arr[g];
            if denom > 0.0 {
                let inv_l = denom.recip();
                let ol = &mut o_lat[g * d_c..(g + 1) * d_c];
                for c in 0..d_c {
                    ol[c] *= inv_l;
                }
                gemv_bias_4x(w_uv_h, ol.as_ptr(), b_v_h, hd, d_c, dst);
            } else {
                for d in 0..hd {
                    *dst.add(d) = 0.0;
                }
            }
        }
        task += nthreads;
    }
}

struct SplitKJob {
    base: UltraAttnJob,
    splits: usize,
    part_m: *mut f32,
    part_l: *mut f32,
    part_o: *mut f32,
}

unsafe fn ultra_attn_splitk_worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let sj = &*(ptr as *const SplitKJob);
    let a = &sj.base;
    let ukv = &*a.ukv;
    let splits = sj.splits;
    let total_tasks = a.n_kv_heads * splits;
    let group = a.n_heads / a.n_kv_heads;
    let hd = a.head_dim;
    let d_c = ukv.d_c;
    let kv_dim = a.n_kv_heads * hd;
    let prod = ukv.producer_for_layer(a.li);

    let w_uk_layer = ukv.w_uk_h.as_ptr().add(a.li * kv_dim * d_c);
    let b_k_layer = ukv.b_k.as_ptr().add(a.li * kv_dim);

    let q_pos = *a.pos;
    let ln = *a.lane as usize;
    let lp = ln * ukv.n_producers + prod;
    let n_slots = ukv.stored_len[lp];
    let base_slot = lp * ukv.max_slots;

    let mut m_arr = [f32::NEG_INFINITY; 32];
    let mut l_arr = [0.0f32; 32];
    let mut o_lat = [0.0f32; 32 * 128];

    let mut task = tid;
    while task < total_tasks {
        let kvh = task / splits;
        let sp = task % splits;
        let s_start = (n_slots * sp) / splits;
        let s_end = (n_slots * (sp + 1)) / splits;

        let w_uk_h = w_uk_layer.add(kvh * hd * d_c);
        let b_k_h = b_k_layer.add(kvh * hd);

        for g in 0..group {
            m_arr[g] = f32::NEG_INFINITY;
            l_arr[g] = 0.0;
        }
        o_lat[..group * d_c].fill(0.0);

        scan_slot_range_4x(
            a,
            ukv,
            0,
            kvh,
            q_pos,
            base_slot,
            s_start,
            s_end,
            w_uk_h,
            b_k_h,
            &mut m_arr[..group],
            &mut l_arr[..group],
            &mut o_lat[..group * d_c],
        );

        let p_off = (kvh * splits + sp) * group;
        for g in 0..group {
            *sj.part_m.add(p_off + g) = m_arr[g];
            *sj.part_l.add(p_off + g) = l_arr[g];
            std::ptr::copy_nonoverlapping(
                o_lat.as_ptr().add(g * d_c),
                sj.part_o.add((p_off + g) * d_c),
                d_c,
            );
        }
        task += nthreads;
    }
}

pub unsafe fn ultra_kv_attend(
    ukv: &mut UltraKvState,
    m: &Model,
    li: usize,
    n_tokens: usize,
    pos: *const i32,
    lane: *const u8,
    q: *const f32,
    out: *mut f32,
    rope_inv_freq: *const f32,
    window: i32,
    recency_rate: f32,
    pool: &Option<Pool>,
) {
    let scale = match m.scoring {
        Scoring::Angular => 1.0,
        Scoring::Dot | Scoring::LensDot => (m.head_dim as f32).sqrt().recip(),
    };
    let n_heads = m.n_heads as usize;
    let n_kv_heads = m.n_kv_heads as usize;
    let hd = m.head_dim as usize;
    let d_c = ukv.d_c;
    let job = UltraAttnJob {
        ukv: ukv as *const UltraKvState,
        li,
        n_tokens,
        n_heads,
        n_kv_heads,
        head_dim: hd,
        scoring: m.scoring,
        scale,
        window,
        recency_rate,
        pos,
        lane,
        q,
        out,
        rope_inv_freq,
    };

    if let Some(p) = pool.as_ref() {
        let nthreads = p.threads();
        let prod = ukv.producer_for_layer(li);
        let ln = *lane as usize;
        let n_slots = ukv.stored_len[ln * ukv.n_producers + prod];
        if n_tokens == 1 && n_kv_heads < nthreads && n_slots >= 32 && d_c <= 128 {
            let splits = (nthreads / n_kv_heads).clamp(2, 4);
            let group = n_heads / n_kv_heads;
            let sj = SplitKJob {
                base: job,
                splits,
                part_m: ukv.split_m.as_mut_ptr(),
                part_l: ukv.split_l.as_mut_ptr(),
                part_o: ukv.split_o.as_mut_ptr(),
            };
            p.parallel(
                ultra_attn_splitk_worker,
                &sj as *const SplitKJob as *const u8,
            );
            let kv_dim = n_kv_heads * hd;
            let w_uv_layer = ukv.w_uv_h.as_ptr().add(li * kv_dim * d_c);
            let b_v_layer = ukv.b_v.as_ptr().add(li * kv_dim);
            let mut merged = [0.0f32; 128];
            for kvh in 0..n_kv_heads {
                let w_uv_h = w_uv_layer.add(kvh * hd * d_c);
                let b_v_h = b_v_layer.add(kvh * hd);
                for g in 0..group {
                    let qh = kvh * group + g;
                    let mut m_max = f32::NEG_INFINITY;
                    for sp in 0..splits {
                        let v = ukv.split_m[(kvh * splits + sp) * group + g];
                        if v > m_max {
                            m_max = v;
                        }
                    }
                    let dst = out.add(qh * hd);
                    if !m_max.is_finite() {
                        for d in 0..hd {
                            *dst.add(d) = 0.0;
                        }
                        continue;
                    }
                    merged[..d_c].fill(0.0);
                    let mut l_tot = 0.0f32;
                    for sp in 0..splits {
                        let idx = (kvh * splits + sp) * group + g;
                        let ms = ukv.split_m[idx];
                        let ls = ukv.split_l[idx];
                        if ls > 0.0 && ms.is_finite() {
                            let corr = (ms - m_max).exp();
                            l_tot += ls * corr;
                            let po = &ukv.split_o[idx * d_c..(idx + 1) * d_c];
                            for c in 0..d_c {
                                merged[c] += po[c] * corr;
                            }
                        }
                    }
                    if l_tot > 0.0 {
                        let inv_l = l_tot.recip();
                        for c in 0..d_c {
                            merged[c] *= inv_l;
                        }
                        gemv_bias_4x(w_uv_h, merged.as_ptr(), b_v_h, hd, d_c, dst);
                    } else {
                        for d in 0..hd {
                            *dst.add(d) = 0.0;
                        }
                    }
                }
            }
            return;
        }
        p.parallel(ultra_attn_worker, &job as *const UltraAttnJob as *const u8);
    } else {
        ultra_attn_worker(&job as *const UltraAttnJob as *const u8, 0, 1);
    }
}

pub struct DirectTurboKvState {
    pub quant: KvCompressQuant,
    pub hadamard: bool,
    pub n_layers: usize,
    pub ced_encoder_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub head_packed_bytes: usize,
    pub block_size: usize,
    pub blocks_per_head: usize,
    pub sink_tokens: usize,
    pub recent_tokens: usize,
    pub pool_stride: usize,
    pub max_slots: usize,
    pub n_lanes: usize,

    pub k_packed: Vec<u8>,
    pub v_packed: Vec<u8>,
    pub k_scales: Vec<u16>,
    pub v_scales: Vec<u16>,
    pub slot_pos: Vec<i32>,
    pub stored_len: Vec<usize>,
    pub seen_len: Vec<usize>,
    pub compacted_lands: Vec<usize>,

    pub b_k: Vec<f32>,
    pub inv_freq: Vec<f32>,
    pub rope_tab_len: usize,
    pub rope_cos_tab: Vec<f32>,
    pub rope_sin_tab: Vec<f32>,

    pub fp16_sinks: usize,
    pub q8_recent: usize,
    pub fp16_k: Vec<u16>,
    pub fp16_v: Vec<u16>,
    pub fp16_pos: Vec<i32>,
    pub q8_k: Vec<i8>,
    pub q8_v: Vec<i8>,
    pub q8_k_scale: Vec<u16>,
    pub q8_v_scale: Vec<u16>,
    pub q8_pos: Vec<i32>,

    pub luts: UltraKvLuts,
}

impl DirectTurboKvState {
    pub fn new(m: &Model, ctx: usize, n_lanes: usize) -> Self {
        let quant = m.kv_compress_quant;
        let hadamard = m.kv_compress_hadamard;
        let full_layers = m.n_layers as usize;
        let ced_encoder_layers =
            if m.ced_enabled && m.ced_encoder_layers > 0 && m.ced_encoder_layers < full_layers {
                m.ced_encoder_layers
            } else {
                0
            };
        let n_layers = if ced_encoder_layers > 0 {
            ced_encoder_layers
        } else {
            full_layers
        };
        let n_kv_heads = m.n_kv_heads as usize;
        let head_dim = m.head_dim as usize;
        let kv_dim = n_kv_heads * head_dim;
        let head_packed_bytes = quant.packed_bytes(head_dim);
        let block_size = match quant {
            KvCompressQuant::Int4
            | KvCompressQuant::Fp4
            | KvCompressQuant::Nf4
            | KvCompressQuant::Nf3 => 32.min(head_dim),
            KvCompressQuant::Int2 | KvCompressQuant::Nf2 => 64.min(head_dim),
            _ => head_dim,
        };
        let blocks_per_head = (head_dim + block_size - 1) / block_size;
        let q8_recent = std::env::var("NEXUS_KV_HOT_RECENT")
            .or_else(|_| std::env::var("NEXUS_KV_FP16_RECENT"))
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(if crate::platform::mobile_profile() {
                512
            } else {
                4096
            })
            .min(ctx);
        let sink_tokens = m.kv_compress_sink_tokens;
        let fp16_sinks = if quant != KvCompressQuant::None && q8_recent > 0 {
            sink_tokens.max(4).min(ctx)
        } else {
            0
        };
        let q8_active = if quant != KvCompressQuant::None {
            q8_recent
        } else {
            0
        };
        let recent_tokens = if m.kv_compress_recent_tokens > 0 {
            m.kv_compress_recent_tokens.max(q8_active).min(ctx)
        } else {
            0
        };
        let pool_stride = m.kv_compress_pool_stride.max(1);
        let max_slots =
            stored_tokens_for_context(ctx, sink_tokens, recent_tokens, pool_stride) + pool_stride + 1;

        let total_slots = n_lanes * n_layers * max_slots;
        let slot_bytes = n_kv_heads * head_packed_bytes;

        let mut b_k = vec![0.0f32; n_layers * kv_dim];
        for li in 0..n_layers {
            unsafe {
                dequantize_tensor(m.tensor(m.layers[li].bk), b_k[li * kv_dim..].as_mut_ptr());
            }
        }
        let rope_half = head_dim / 2;
        let rope_tab_len = ctx.min(65536);
        let mut rope_cos_tab = vec![0.0f32; rope_tab_len * rope_half];
        let mut rope_sin_tab = vec![0.0f32; rope_tab_len * rope_half];
        let mut inv_freq = vec![0.0f32; rope_half];
        for i in 0..rope_half {
            inv_freq[i] = m.rope_theta.powf(-(2.0 * i as f32) / (head_dim as f32));
        }
        for p in 0..rope_tab_len {
            let fp = p as f32;
            let base = p * rope_half;
            for i in 0..rope_half {
                let (sn, cs) = (fp * inv_freq[i]).sin_cos();
                rope_cos_tab[base + i] = cs;
                rope_sin_tab[base + i] = sn;
            }
        }

        let fp16_slots = n_lanes * n_layers * fp16_sinks;
        let q8_slots = n_lanes * n_layers * q8_active;

        Self {
            quant,
            hadamard,
            n_layers,
            ced_encoder_layers,
            n_kv_heads,
            head_dim,
            head_packed_bytes,
            block_size,
            blocks_per_head,
            sink_tokens,
            recent_tokens,
            pool_stride,
            max_slots,
            n_lanes,
            k_packed: vec![0u8; total_slots * slot_bytes],
            v_packed: vec![0u8; total_slots * slot_bytes],
            k_scales: vec![0u16; total_slots * n_kv_heads * blocks_per_head],
            v_scales: vec![0u16; total_slots * n_kv_heads * blocks_per_head],
            slot_pos: vec![0i32; total_slots],
            stored_len: vec![0usize; n_lanes * n_layers],
            seen_len: vec![0usize; n_lanes * n_layers],
            compacted_lands: vec![0usize; n_lanes * n_layers],
            b_k,
            inv_freq,
            rope_tab_len,
            rope_cos_tab,
            rope_sin_tab,
            fp16_sinks,
            q8_recent: q8_active,
            fp16_k: vec![0u16; fp16_slots * kv_dim],
            fp16_v: vec![0u16; fp16_slots * kv_dim],
            fp16_pos: vec![-1i32; fp16_slots],
            q8_k: vec![0i8; q8_slots * kv_dim],
            q8_v: vec![0i8; q8_slots * kv_dim],
            q8_k_scale: vec![0u16; q8_slots * n_kv_heads],
            q8_v_scale: vec![0u16; q8_slots * n_kv_heads],
            q8_pos: vec![-1i32; q8_slots],
            luts: UltraKvLuts::build(),
        }
    }

    #[inline]
    pub unsafe fn rope_cos_sin(
        &self,
        pos: usize,
        cos_buf: &mut [f32; 256],
        sin_buf: &mut [f32; 256],
    ) -> (*const f32, *const f32) {
        let rope_half = self.head_dim / 2;
        if pos < self.rope_tab_len {
            let roff = pos * rope_half;
            (
                self.rope_cos_tab.as_ptr().add(roff),
                self.rope_sin_tab.as_ptr().add(roff),
            )
        } else {
            let fp = pos as f32;
            for i in 0..rope_half {
                let (sn, cs) = (fp * self.inv_freq[i]).sin_cos();
                cos_buf[i] = cs;
                sin_buf[i] = sn;
            }
            (cos_buf.as_ptr(), sin_buf.as_ptr())
        }
    }

    pub fn reset(&mut self) {
        self.stored_len.fill(0);
        self.seen_len.fill(0);
        self.compacted_lands.fill(0);
        self.fp16_pos.fill(-1);
        self.q8_pos.fill(-1);
    }

    pub fn can_truncate_cleanly(&self, keep_tokens: usize) -> bool {
        if keep_tokens == 0 {
            return true;
        }
        for li in 0..self.n_layers {
            if self.pool_stride <= 1 {
                if self.recent_tokens > 0
                    && self.seen_len[li] > self.sink_tokens + self.recent_tokens
                {
                    return false;
                }
            } else if self.compacted_lands[li] > 0 {
                let compacted_end = self.sink_tokens + self.compacted_lands[li] * self.pool_stride;
                if keep_tokens < compacted_end {
                    return false;
                }
            }
        }
        true
    }

    pub fn truncate(&mut self, keep_tokens: usize) {
        if keep_tokens == 0 {
            self.reset();
            return;
        }
        for lane in 0..self.n_lanes {
            for li in 0..self.n_layers {
                let ll = lane * self.n_layers + li;
                if self.seen_len[ll] > keep_tokens {
                    let base = ll * self.max_slots;
                    let cur = self.stored_len[ll];
                    let mut new_len = 0;
                    while new_len < cur && (self.slot_pos[base + new_len] as usize) < keep_tokens {
                        new_len += 1;
                    }
                    self.stored_len[ll] = new_len;
                    self.seen_len[ll] = keep_tokens;
                    if self.fp16_sinks > 0 {
                        let fbase = ll * self.fp16_sinks;
                        for s in 0..self.fp16_sinks {
                            if self.fp16_pos[fbase + s] >= keep_tokens as i32 {
                                self.fp16_pos[fbase + s] = -1;
                            }
                        }
                    }
                    if self.q8_recent > 0 {
                        let qbase = ll * self.q8_recent;
                        for s in 0..self.q8_recent {
                            if self.q8_pos[qbase + s] >= keep_tokens as i32 {
                                self.q8_pos[qbase + s] = -1;
                            }
                        }
                    }
                }
            }
        }
    }

    #[inline]
    pub fn kv_layer_for(&self, li: usize) -> usize {
        if self.ced_encoder_layers > 0 && li >= self.ced_encoder_layers {
            self.ced_encoder_layers - 1
        } else {
            li
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.k_packed.len()
            + self.v_packed.len()
            + self.q8_k.len()
            + self.q8_v.len()
            + (self.k_scales.len()
                + self.v_scales.len()
                + self.fp16_k.len()
                + self.fp16_v.len()
                + self.q8_k_scale.len()
                + self.q8_v_scale.len())
                * 2
    }

    pub unsafe fn store_kv(
        &mut self,
        li: usize,
        scoring: Scoring,
        knew: *const f32,
        vnew: *const f32,
        n_tokens: usize,
        pos: *const i32,
        lane: *const u8,
    ) {
        if self.ced_encoder_layers > 0 && li >= self.ced_encoder_layers {
            return;
        }
        let hd = self.head_dim;
        let kvh_n = self.n_kv_heads;
        let kv_dim = kvh_n * hd;
        let hpb = self.head_packed_bytes;
        let slot_bytes = kvh_n * hpb;
        let mut buf = [0.0f32; 512];

        for t in 0..n_tokens {
            let ln = *lane.add(t) as usize;
            let p = *pos.add(t);
            let ll = ln * self.n_layers + li;
            let base_slot = ll * self.max_slots;
            let cur_len = self.stored_len[ll];
            let prev_seen = self.seen_len[ll];
            let write_idx = cur_len.min(self.max_slots - 1);
            let slot_idx = base_slot + write_idx;

            let bs = self.block_size;
            let bph = self.blocks_per_head;
            let b_bytes = self.quant.packed_bytes(bs);
            let slot_scales = kvh_n * bph;
            let bk_layer = &self.b_k[li * kv_dim..(li + 1) * kv_dim];
            let mut bk_rot = [0.0f32; 512];
            let mut cos_tmp = [0.0f32; 256];
            let mut sin_tmp = [0.0f32; 256];
            let use_bias_decouple = scoring != Scoring::Angular && !self.inv_freq.is_empty();
            let (rope_cp, rope_sp) = if use_bias_decouple {
                self.rope_cos_sin(p as usize, &mut cos_tmp, &mut sin_tmp)
            } else {
                (std::ptr::null(), std::ptr::null())
            };
            for kvh in 0..kvh_n {
                let ksrc = std::slice::from_raw_parts(knew.add(t * kv_dim + kvh * hd), hd);
                buf[..hd].copy_from_slice(ksrc);
                if use_bias_decouple {
                    bk_rot[..hd].copy_from_slice(&bk_layer[kvh * hd..(kvh + 1) * hd]);
                    rope_apply(bk_rot.as_mut_ptr(), hd, rope_cp, rope_sp);
                    nsimd::axpy_f32(buf.as_mut_ptr(), bk_rot.as_ptr(), -1.0, hd);
                }
                if scoring == Scoring::Angular {
                    let ss = nsimd::dot_f32(buf.as_ptr(), buf.as_ptr(), hd);
                    let inv = ss.sqrt().max(NORM_EPS).recip();
                    nsimd::vec_scale(buf.as_mut_ptr(), inv, hd);
                }
                if self.hadamard {
                    wht_inplace(&mut buf[..hd]);
                }
                let pu = p as usize;
                if pu < self.fp16_sinks {
                    let fidx = ll * self.fp16_sinks + pu;
                    let foff = fidx * kv_dim + kvh * hd;
                    nsimd::f32_to_f16_bulk(
                        buf.as_ptr(),
                        self.fp16_k.as_mut_ptr().add(foff),
                        hd,
                    );
                } else if self.q8_recent > 0 {
                    let qslot = (pu - self.fp16_sinks) % self.q8_recent;
                    let qidx = ll * self.q8_recent + qslot;
                    let qoff = qidx * kv_dim + kvh * hd;
                    let scale = nsimd::quantize_i8(
                        buf.as_ptr(),
                        self.q8_k.as_mut_ptr().add(qoff) as *mut u8,
                        hd,
                    );
                    self.q8_k_scale[qidx * kvh_n + kvh] = half_from_f32(scale);
                }
                let boff = slot_idx * slot_bytes + kvh * hpb;
                let soff = slot_idx * slot_scales + kvh * bph;
                for b in 0..bph {
                    let d0 = b * bs;
                    let d1 = (d0 + bs).min(hd);
                    let p0 = boff + b * b_bytes;
                    let p1 = (p0 + b_bytes).min(boff + hpb);
                    let ks = quantize_slot(&buf[d0..d1], self.quant, false, &mut self.k_packed[p0..p1]);
                    self.k_scales[soff + b] = half_from_f32(ks);
                }

                let vsrc = std::slice::from_raw_parts(vnew.add(t * kv_dim + kvh * hd), hd);
                buf[..hd].copy_from_slice(vsrc);
                if self.hadamard {
                    wht_inplace(&mut buf[..hd]);
                }
                if pu < self.fp16_sinks {
                    let fidx = ll * self.fp16_sinks + pu;
                    let foff = fidx * kv_dim + kvh * hd;
                    nsimd::f32_to_f16_bulk(
                        buf.as_ptr(),
                        self.fp16_v.as_mut_ptr().add(foff),
                        hd,
                    );
                } else if self.q8_recent > 0 {
                    let qslot = (pu - self.fp16_sinks) % self.q8_recent;
                    let qidx = ll * self.q8_recent + qslot;
                    let qoff = qidx * kv_dim + kvh * hd;
                    let scale = nsimd::quantize_i8(
                        buf.as_ptr(),
                        self.q8_v.as_mut_ptr().add(qoff) as *mut u8,
                        hd,
                    );
                    self.q8_v_scale[qidx * kvh_n + kvh] = half_from_f32(scale);
                }
                for b in 0..bph {
                    let d0 = b * bs;
                    let d1 = (d0 + bs).min(hd);
                    let p0 = boff + b * b_bytes;
                    let p1 = (p0 + b_bytes).min(boff + hpb);
                    let vs = quantize_slot(&buf[d0..d1], self.quant, false, &mut self.v_packed[p0..p1]);
                    self.v_scales[soff + b] = half_from_f32(vs);
                }
            }
            let pu = p as usize;
            if pu < self.fp16_sinks {
                self.fp16_pos[ll * self.fp16_sinks + pu] = p;
            } else if self.q8_recent > 0 {
                let qslot = (pu - self.fp16_sinks) % self.q8_recent;
                self.q8_pos[ll * self.q8_recent + qslot] = p;
            }

            self.slot_pos[slot_idx] = p;
            self.stored_len[ll] = write_idx + 1;
            let curr_seen = (p as usize + 1).max(prev_seen + 1);
            self.seen_len[ll] = curr_seen;

            if self.recent_tokens > 0 {
                self.compact_temporal(ll, prev_seen, curr_seen);
            }
        }
    }

    fn compact_temporal(&mut self, ll: usize, prev_seen: usize, curr_seen: usize) {
        let recent = self.recent_tokens;
        let sink = self.sink_tokens;
        let stride = self.pool_stride;
        let base_slot = ll * self.max_slots;
        let cur_len = self.stored_len[ll];
        let kvh_n = self.n_kv_heads;
        let hpb = self.head_packed_bytes;
        let slot_bytes = kvh_n * hpb;
        let bs = self.block_size;
        let bph = self.blocks_per_head;
        let b_bytes = self.quant.packed_bytes(bs);
        let slot_scales = kvh_n * bph;

        if stride <= 1 {
            let max_len = sink + recent;
            if cur_len <= max_len {
                return;
            }
            let drop = cur_len - max_len;
            let src_start = sink + drop;
            let keep_tail = cur_len - src_start;
            self.k_packed.copy_within(
                (base_slot + src_start) * slot_bytes..(base_slot + cur_len) * slot_bytes,
                (base_slot + sink) * slot_bytes,
            );
            self.v_packed.copy_within(
                (base_slot + src_start) * slot_bytes..(base_slot + cur_len) * slot_bytes,
                (base_slot + sink) * slot_bytes,
            );
            self.k_scales.copy_within(
                (base_slot + src_start) * slot_scales..(base_slot + cur_len) * slot_scales,
                (base_slot + sink) * slot_scales,
            );
            self.v_scales.copy_within(
                (base_slot + src_start) * slot_scales..(base_slot + cur_len) * slot_scales,
                (base_slot + sink) * slot_scales,
            );
            self.slot_pos
                .copy_within(base_slot + src_start..base_slot + cur_len, base_slot + sink);
            self.stored_len[ll] = sink + keep_tail;
            return;
        }

        let _ = prev_seen;
        let curr_m = curr_seen.saturating_sub(sink + recent);
        let prev_land = self.compacted_lands[ll];
        let curr_land = curr_m / stride;
        let new_land = curr_land.saturating_sub(prev_land);
        if new_land == 0 {
            return;
        }
        let pool_start = sink + prev_land;
        let pool_end = pool_start + new_land * stride;
        if pool_end > cur_len {
            return;
        }

        let hd = self.head_dim;
        let inv_stride = 1.0 / (stride as f32);
        let mut acc_k = [0.0f32; 512];
        let mut acc_v = [0.0f32; 512];
        let mut dec = [0.0f32; 512];

        for k in 0..new_land {
            let s0 = pool_start + k * stride;
            let dst_slot = base_slot + pool_start + k;
            for kvh in 0..kvh_n {
                acc_k[..hd].fill(0.0);
                acc_v[..hd].fill(0.0);
                for j in 0..stride {
                    let slot = base_slot + s0 + j;
                    let boff = slot * slot_bytes + kvh * hpb;
                    let soff = slot * slot_scales + kvh * bph;
                    for b in 0..bph {
                        let d0 = b * bs;
                        let d1 = (d0 + bs).min(hd);
                        let p0 = boff + b * b_bytes;
                        let p1 = (p0 + b_bytes).min(boff + hpb);
                        let ks = f32_from_half(self.k_scales[soff + b]);
                        dequantize_slot(&self.k_packed[p0..p1], Some(ks), self.quant, &self.luts, &mut dec[d0..d1]);
                        for d in d0..d1 {
                            acc_k[d] += dec[d];
                        }
                        let vs = f32_from_half(self.v_scales[soff + b]);
                        dequantize_slot(&self.v_packed[p0..p1], Some(vs), self.quant, &self.luts, &mut dec[d0..d1]);
                        for d in d0..d1 {
                            acc_v[d] += dec[d];
                        }
                    }
                }
                for d in 0..hd {
                    acc_k[d] *= inv_stride;
                    acc_v[d] *= inv_stride;
                }
                let doff = dst_slot * slot_bytes + kvh * hpb;
                let dsoff = dst_slot * slot_scales + kvh * bph;
                for b in 0..bph {
                    let d0 = b * bs;
                    let d1 = (d0 + bs).min(hd);
                    let p0 = doff + b * b_bytes;
                    let p1 = (p0 + b_bytes).min(doff + hpb);
                    let ks = quantize_slot(&acc_k[d0..d1], self.quant, false, &mut self.k_packed[p0..p1]);
                    self.k_scales[dsoff + b] = half_from_f32(ks);
                    let vs = quantize_slot(&acc_v[d0..d1], self.quant, false, &mut self.v_packed[p0..p1]);
                    self.v_scales[dsoff + b] = half_from_f32(vs);
                }
            }
            self.slot_pos[dst_slot] = self.slot_pos[base_slot + s0 + (stride - 1) / 2];
        }

        let tail_src = pool_end;
        let tail_dst = pool_start + new_land;
        let tail_len = cur_len - tail_src;
        if tail_len > 0 {
            self.k_packed.copy_within(
                (base_slot + tail_src) * slot_bytes..(base_slot + cur_len) * slot_bytes,
                (base_slot + tail_dst) * slot_bytes,
            );
            self.v_packed.copy_within(
                (base_slot + tail_src) * slot_bytes..(base_slot + cur_len) * slot_bytes,
                (base_slot + tail_dst) * slot_bytes,
            );
            self.k_scales.copy_within(
                (base_slot + tail_src) * slot_scales..(base_slot + cur_len) * slot_scales,
                (base_slot + tail_dst) * slot_scales,
            );
            self.v_scales.copy_within(
                (base_slot + tail_src) * slot_scales..(base_slot + cur_len) * slot_scales,
                (base_slot + tail_dst) * slot_scales,
            );
            self.slot_pos
                .copy_within(base_slot + tail_src..base_slot + cur_len, base_slot + tail_dst);
        }
        self.stored_len[ll] = tail_dst + tail_len;
        self.compacted_lands[ll] = prev_land + new_land;
    }
}

struct DirectAttnJob {
    dkv: *const DirectTurboKvState,
    li: usize,
    n_tokens: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scoring: Scoring,
    scale: f32,
    window: i32,
    recency_rate: f32,
    pos: *const i32,
    lane: *const u8,
    q: *const f32,
    out: *mut f32,
    tier_mass_out: *mut [f32; 3],
    trace_out: *mut f32,
    trace_start: usize,
    trace_len: usize,
}

const DIRECT_ATTN_BLK: usize = 16;

#[inline]
unsafe fn direct_prep_queries(
    a: &DirectAttnJob,
    dkv: &DirectTurboKvState,
    bk_layer: *const f32,
    t: usize,
    kvh: usize,
    group: usize,
    hd: usize,
    q_had: &mut [f32],
    qb_cos: &mut [f32],
    qb_sin: &mut [f32],
) {
    let qdim = a.n_heads * hd;
    let rope_half = hd / 2;
    let need_bk = a.scoring != Scoring::Angular && !dkv.inv_freq.is_empty();
    let bk_h = bk_layer.add(kvh * hd);
    for g in 0..group {
        let qh = kvh * group + g;
        let q_orig = a.q.add(t * qdim + qh * hd);
        let qdst = &mut q_had[g * hd..(g + 1) * hd];
        std::ptr::copy_nonoverlapping(q_orig, qdst.as_mut_ptr(), hd);
        if dkv.hadamard {
            wht_inplace(qdst);
        }
        if need_bk {
            let qc = qb_cos.as_mut_ptr().add(g * rope_half);
            let qs = qb_sin.as_mut_ptr().add(g * rope_half);
            for i in 0..rope_half {
                let q0 = *q_orig.add(i);
                let q1 = *q_orig.add(i + rope_half);
                let b0 = *bk_h.add(i);
                let b1 = *bk_h.add(i + rope_half);
                *qc.add(i) = q0 * b0 + q1 * b1;
                *qs.add(i) = q1 * b0 - q0 * b1;
            }
        }
    }
}

#[inline]
unsafe fn direct_scan_range_fast(
    a: &DirectAttnJob,
    dkv: &DirectTurboKvState,
    kvh: usize,
    q_pos: i32,
    ll: usize,
    base_slot: usize,
    s_start: usize,
    s_end: usize,
    group: usize,
    hd: usize,
    q_had: &[f32],
    qb_cos: &[f32],
    qb_sin: &[f32],
    m_arr: &mut [f32],
    l_arr: &mut [f32],
    tier_l: &mut [[f32; 3]],
    o_had: &mut [f32],
    mut raw_scores: Option<&mut [[f32; 64]; 8]>,
) {
    let kvh_n = a.n_kv_heads;
    let kv_dim = kvh_n * hd;
    let hpb = dkv.head_packed_bytes;
    let slot_bytes = kvh_n * hpb;
    let rope_half = hd / 2;
    let bs = dkv.block_size;
    let bph = dkv.blocks_per_head;
    let b_bytes = dkv.quant.packed_bytes(bs);
    let slot_scales = kvh_n * bph;

    let mut scores = [[0.0f32; DIRECT_ATTN_BLK]; 8];
    let mut slot_tier = [0u8; DIRECT_ATTN_BLK];
    let mut slot_off = [0usize; DIRECT_ATTN_BLK];
    let mut slot_vscale = [0.0f32; DIRECT_ATTN_BLK];
    let mut v_f32_blk = [0.0f32; DIRECT_ATTN_BLK * 256];
    let mut k_had = [0.0f32; 256];
    let mut dots = [0.0f32; 8];
    let mut sc_cos = [0.0f32; 8];
    let mut sc_sin = [0.0f32; 8];

    let mut b_len = 0usize;
    let mut t3_cnt = 0usize;

    let flush = |b_len: usize,
                 scores: &mut [[f32; DIRECT_ATTN_BLK]; 8],
                 slot_tier: &[u8; DIRECT_ATTN_BLK],
                 slot_off: &[usize; DIRECT_ATTN_BLK],
                 slot_vscale: &[f32; DIRECT_ATTN_BLK],
                 v_f32_blk: &[f32; DIRECT_ATTN_BLK * 256],
                 m_arr: &mut [f32],
                 l_arr: &mut [f32],
                 tier_l: &mut [[f32; 3]],
                 o_had: &mut [f32]| {
        for g in 0..group {
            let row = &mut scores[g];
            let mut bmax = row[0];
            for b in 1..b_len {
                if row[b] > bmax {
                    bmax = row[b];
                }
            }
            let old_m = m_arr[g];
            let new_m = if bmax > old_m { bmax } else { old_m };
            if old_m.is_finite() && new_m > old_m {
                let alpha = (old_m - new_m).exp();
                l_arr[g] *= alpha;
                tier_l[g][0] *= alpha;
                tier_l[g][1] *= alpha;
                tier_l[g][2] *= alpha;
                nsimd::vec_scale(o_had.as_mut_ptr().add(g * hd), alpha, hd);
            }
            let mut wsum = 0.0f32;
            let mut t1 = 0.0f32;
            let mut t2 = 0.0f32;
            let mut t3 = 0.0f32;
            for b in 0..b_len {
                let w = (row[b] - new_m).exp();
                row[b] = w;
                wsum += w;
                match slot_tier[b] {
                    1 => t1 += w,
                    2 => t2 += w,
                    _ => t3 += w,
                }
            }
            l_arr[g] += wsum;
            tier_l[g][0] += t1;
            tier_l[g][1] += t2;
            tier_l[g][2] += t3;
            m_arr[g] = new_m;
        }

        let sc_base = scores.as_ptr() as *const f32;
        let mut b = 0usize;
        while b < b_len {
            let tier = slot_tier[b];
            let mut run_end = b + 1;
            if tier == 1 {
                while run_end < b_len
                    && slot_tier[run_end] == 1
                    && slot_off[run_end] == slot_off[run_end - 1] + kv_dim
                {
                    run_end += 1;
                }
                nsimd::axpy_f16_group_block(
                    dkv.fp16_v.as_ptr().add(slot_off[b]),
                    kv_dim,
                    sc_base.add(b),
                    DIRECT_ATTN_BLK,
                    run_end - b,
                    o_had.as_mut_ptr(),
                    hd,
                    group,
                );
            } else if tier == 2 {
                while run_end < b_len
                    && slot_tier[run_end] == 2
                    && slot_off[run_end] == slot_off[run_end - 1] + kv_dim
                {
                    run_end += 1;
                }
                nsimd::axpy_i8_group_block(
                    dkv.q8_v.as_ptr().add(slot_off[b]),
                    kv_dim,
                    slot_vscale.as_ptr().add(b),
                    1,
                    sc_base.add(b),
                    DIRECT_ATTN_BLK,
                    run_end - b,
                    o_had.as_mut_ptr(),
                    hd,
                    group,
                );
            } else {
                while run_end < b_len && slot_tier[run_end] == 3 {
                    run_end += 1;
                }
                nsimd::axpy_f32_group_block(
                    v_f32_blk.as_ptr().add(slot_off[b] * hd),
                    hd,
                    sc_base.add(b),
                    DIRECT_ATTN_BLK,
                    run_end - b,
                    o_had.as_mut_ptr(),
                    hd,
                    group,
                );
            }
            b = run_end;
        }
    };

    for s in s_start..s_end {
        let slot = base_slot + s;
        let k_pos = dkv.slot_pos[slot];
        if k_pos > q_pos {
            continue;
        }
        if a.window > 0 && q_pos - k_pos > a.window {
            continue;
        }
        let kpu = k_pos as usize;
        let mut used_hot = false;
        if kpu < dkv.fp16_sinks {
            let fidx = ll * dkv.fp16_sinks + kpu;
            if dkv.fp16_pos[fidx] == k_pos {
                let foff = fidx * kv_dim + kvh * hd;
                nsimd::dot_f16_group_dyn(
                    dkv.fp16_k.as_ptr().add(foff),
                    q_had.as_ptr(),
                    hd,
                    dots.as_mut_ptr(),
                    group,
                );
                slot_tier[b_len] = 1;
                slot_off[b_len] = foff;
                used_hot = true;
            }
        } else if dkv.q8_recent > 0 {
            let qslot = (kpu - dkv.fp16_sinks) % dkv.q8_recent;
            let qidx = ll * dkv.q8_recent + qslot;
            if dkv.q8_pos[qidx] == k_pos {
                let qoff = qidx * kv_dim + kvh * hd;
                let ks = f32_from_half(dkv.q8_k_scale[qidx * kvh_n + kvh]);
                let vs = f32_from_half(dkv.q8_v_scale[qidx * kvh_n + kvh]);
                nsimd::dot_i8_group_dyn(
                    dkv.q8_k.as_ptr().add(qoff),
                    ks,
                    q_had.as_ptr(),
                    hd,
                    dots.as_mut_ptr(),
                    group,
                );
                slot_tier[b_len] = 2;
                slot_off[b_len] = qoff;
                slot_vscale[b_len] = vs;
                used_hot = true;
            }
        }
        if !used_hot {
            let boff = slot * slot_bytes + kvh * hpb;
            let soff = slot * slot_scales + kvh * bph;
            let v_dst = &mut v_f32_blk[t3_cnt * hd..(t3_cnt + 1) * hd];
            for b in 0..bph {
                let d0 = b * bs;
                let d1 = (d0 + bs).min(hd);
                let p0 = boff + b * b_bytes;
                let p1 = (p0 + b_bytes).min(boff + hpb);
                let ks = f32_from_half(dkv.k_scales[soff + b]);
                dequantize_slot(
                    &dkv.k_packed[p0..p1],
                    Some(ks),
                    dkv.quant,
                    &dkv.luts,
                    &mut k_had[d0..d1],
                );
                let vs = f32_from_half(dkv.v_scales[soff + b]);
                dequantize_slot(
                    &dkv.v_packed[p0..p1],
                    Some(vs),
                    dkv.quant,
                    &dkv.luts,
                    &mut v_dst[d0..d1],
                );
            }
            nsimd::dot_f32_group_dyn(
                k_had.as_ptr(),
                q_had.as_ptr(),
                hd,
                dots.as_mut_ptr(),
                group,
            );
            slot_tier[b_len] = 3;
            slot_off[b_len] = t3_cnt;
            t3_cnt += 1;
        }

        if a.scoring != Scoring::Angular && !dkv.inv_freq.is_empty() {
            let mut cos_tmp = [0.0f32; 256];
            let mut sin_tmp = [0.0f32; 256];
            let (cp, sp) = dkv.rope_cos_sin(kpu, &mut cos_tmp, &mut sin_tmp);
            nsimd::dot_f32_group_dyn(
                cp,
                qb_cos.as_ptr(),
                rope_half,
                sc_cos.as_mut_ptr(),
                group,
            );
            nsimd::dot_f32_group_dyn(
                sp,
                qb_sin.as_ptr(),
                rope_half,
                sc_sin.as_mut_ptr(),
                group,
            );
            for g in 0..group {
                dots[g] += sc_cos[g] + sc_sin[g];
            }
        }

        let recency_pen = if a.recency_rate > 0.0 {
            a.recency_rate * ((q_pos - k_pos) as f32 + 1.0).ln()
        } else {
            0.0
        };
        for g in 0..group {
            let sc = dots[g] * a.scale - recency_pen;
            scores[g][b_len] = sc;
            if let Some(ref mut rs) = raw_scores {
                if kpu >= a.trace_start && kpu < a.trace_start + a.trace_len {
                    let rel = kpu - a.trace_start;
                    if rel < 64 {
                        rs[g][rel] = sc;
                    }
                }
            }
        }
        b_len += 1;
        if b_len == DIRECT_ATTN_BLK {
            flush(
                b_len,
                &mut scores,
                &slot_tier,
                &slot_off,
                &slot_vscale,
                &v_f32_blk,
                m_arr,
                l_arr,
                tier_l,
                o_had,
            );
            b_len = 0;
            t3_cnt = 0;
        }
    }
    if b_len > 0 {
        flush(
            b_len,
            &mut scores,
            &slot_tier,
            &slot_off,
            &slot_vscale,
            &v_f32_blk,
            m_arr,
            l_arr,
            tier_l,
            o_had,
        );
    }
}

unsafe fn direct_attn_worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const DirectAttnJob);
    let dkv = &*a.dkv;
    let total_tasks = a.n_tokens * a.n_kv_heads;
    let group = a.n_heads / a.n_kv_heads;
    let hd = a.head_dim;
    let qdim = a.n_heads * hd;
    let kv_dim = a.n_kv_heads * hd;
    let kvh_n = a.n_kv_heads;
    let hpb = dkv.head_packed_bytes;
    let slot_bytes = kvh_n * hpb;
    let rope_half = hd / 2;
    let kv_li = dkv.kv_layer_for(a.li);
    let bk_layer = dkv.b_k.as_ptr().add(kv_li * kv_dim);

    let mut q_had = [0.0f32; 32 * 256];
    let mut qb_cos = [0.0f32; 8 * 128];
    let mut qb_sin = [0.0f32; 8 * 128];
    let mut k_had = [0.0f32; 512];
    let mut v_had = [0.0f32; 512];
    let mut bk_rot = [0.0f32; 512];
    let mut m_arr = [f32::NEG_INFINITY; 32];
    let mut l_arr = [0.0f32; 32];
    let mut tier_l = [[0.0f32; 3]; 32];
    let mut o_had = [0.0f32; 32 * 256];
    let mut raw_scores = [[f32::NEG_INFINITY; 64]; 8];
    let want_trace = !a.trace_out.is_null() && a.trace_len > 0 && a.trace_len <= 64;

    let fast_ok = group <= 8 && hd <= 256;

    let mut task = tid;
    while task < total_tasks {
        let t = task / kvh_n;
        let kvh = task % kvh_n;
        let q_pos = *a.pos.add(t);
        let ln = *a.lane.add(t) as usize;
        let ll = ln * dkv.n_layers + kv_li;
        let n_slots = dkv.stored_len[ll];
        let base_slot = ll * dkv.max_slots;

        for g in 0..group {
            m_arr[g] = f32::NEG_INFINITY;
            l_arr[g] = 0.0;
            tier_l[g] = [0.0; 3];
        }
        o_had[..group * hd].fill(0.0);

        if fast_ok {
            let qp = q_pos as usize;
            let record_this =
                want_trace && qp >= a.trace_start && qp < a.trace_start + a.trace_len;
            if record_this {
                for g in 0..group {
                    raw_scores[g][..a.trace_len].fill(f32::NEG_INFINITY);
                }
            }
            direct_prep_queries(
                a,
                dkv,
                bk_layer,
                t,
                kvh,
                group,
                hd,
                &mut q_had[..group * hd],
                &mut qb_cos[..group * rope_half],
                &mut qb_sin[..group * rope_half],
            );
            direct_scan_range_fast(
                a,
                dkv,
                kvh,
                q_pos,
                ll,
                base_slot,
                0,
                n_slots,
                group,
                hd,
                &q_had[..group * hd],
                &qb_cos[..group * rope_half],
                &qb_sin[..group * rope_half],
                &mut m_arr[..group],
                &mut l_arr[..group],
                &mut tier_l[..group],
                &mut o_had[..group * hd],
                if record_this {
                    Some(&mut raw_scores)
                } else {
                    None
                },
            );
            if record_this {
                let tlen = a.trace_len;
                let qi = qp - a.trace_start;
                for g in 0..group {
                    let qh = kvh * group + g;
                    let denom = l_arr[g];
                    let inv_l = if denom > 0.0 { denom.recip() } else { 0.0 };
                    let dst = a.trace_out.add((qh * tlen + qi) * tlen);
                    for ki in 0..tlen {
                        let sc = raw_scores[g][ki];
                        let p = if ki <= qi && sc.is_finite() && inv_l > 0.0 {
                            (sc - m_arr[g]).exp() * inv_l
                        } else {
                            0.0
                        };
                        *dst.add(ki) = p;
                    }
                }
            }
        } else {
            for g in 0..group {
                let qh = kvh * group + g;
                let qsrc = std::slice::from_raw_parts(a.q.add(t * qdim + qh * hd), hd);
                let qdst = &mut q_had[g * hd..(g + 1) * hd];
                qdst.copy_from_slice(qsrc);
                if dkv.hadamard {
                    wht_inplace(qdst);
                }
            }
            for s in 0..n_slots {
                let slot = base_slot + s;
                let k_pos = dkv.slot_pos[slot];
                if k_pos > q_pos {
                    continue;
                }
                if a.window > 0 && q_pos - k_pos > a.window {
                    continue;
                }
                let mut used_hot = false;
                let kpu = k_pos as usize;
                if kpu < dkv.fp16_sinks {
                    let fidx = ll * dkv.fp16_sinks + kpu;
                    if dkv.fp16_pos[fidx] == k_pos {
                        let foff = fidx * kv_dim + kvh * hd;
                        nsimd::convert_f16(dkv.fp16_k.as_ptr().add(foff), k_had.as_mut_ptr(), hd);
                        nsimd::convert_f16(dkv.fp16_v.as_ptr().add(foff), v_had.as_mut_ptr(), hd);
                        used_hot = true;
                    }
                } else if dkv.q8_recent > 0 {
                    let qslot = (kpu - dkv.fp16_sinks) % dkv.q8_recent;
                    let qidx = ll * dkv.q8_recent + qslot;
                    if dkv.q8_pos[qidx] == k_pos {
                        let qoff = qidx * kv_dim + kvh * hd;
                        let ks = f32_from_half(dkv.q8_k_scale[qidx * kvh_n + kvh]);
                        let vs = f32_from_half(dkv.q8_v_scale[qidx * kvh_n + kvh]);
                        nsimd::convert_i8_scaled(
                            dkv.q8_k.as_ptr().add(qoff) as *const u8,
                            ks,
                            k_had.as_mut_ptr(),
                            hd,
                        );
                        nsimd::convert_i8_scaled(
                            dkv.q8_v.as_ptr().add(qoff) as *const u8,
                            vs,
                            v_had.as_mut_ptr(),
                            hd,
                        );
                        used_hot = true;
                    }
                }
                if !used_hot {
                    let bs = dkv.block_size;
                    let bph = dkv.blocks_per_head;
                    let b_bytes = dkv.quant.packed_bytes(bs);
                    let slot_scales = kvh_n * bph;
                    let boff = slot * slot_bytes + kvh * hpb;
                    let soff = slot * slot_scales + kvh * bph;
                    for b in 0..bph {
                        let d0 = b * bs;
                        let d1 = (d0 + bs).min(hd);
                        let p0 = boff + b * b_bytes;
                        let p1 = (p0 + b_bytes).min(boff + hpb);
                        let ks = f32_from_half(dkv.k_scales[soff + b]);
                        dequantize_slot(&dkv.k_packed[p0..p1], Some(ks), dkv.quant, &dkv.luts, &mut k_had[d0..d1]);
                        let vs = f32_from_half(dkv.v_scales[soff + b]);
                        dequantize_slot(&dkv.v_packed[p0..p1], Some(vs), dkv.quant, &dkv.luts, &mut v_had[d0..d1]);
                    }
                }

                let recency_pen = if a.recency_rate > 0.0 {
                    a.recency_rate * ((q_pos - k_pos) as f32 + 1.0).ln()
                } else {
                    0.0
                };
                let add_bk = a.scoring != Scoring::Angular && !dkv.inv_freq.is_empty();
                if add_bk {
                    let bk_h = std::slice::from_raw_parts(bk_layer.add(kvh * hd), hd);
                    bk_rot[..hd].copy_from_slice(bk_h);
                    let mut cos_tmp = [0.0f32; 256];
                    let mut sin_tmp = [0.0f32; 256];
                    let (cp, sp) = dkv.rope_cos_sin(kpu, &mut cos_tmp, &mut sin_tmp);
                    rope_apply(bk_rot.as_mut_ptr(), hd, cp, sp);
                }

                for g in 0..group {
                    let qh = kvh * group + g;
                    let q_ptr = q_had.as_ptr().add(g * hd);
                    let mut dot = nsimd::dot_f32(q_ptr, k_had.as_ptr(), hd);
                    if add_bk {
                        let q_orig = a.q.add(t * qdim + qh * hd);
                        dot += nsimd::dot_f32(q_orig, bk_rot.as_ptr(), hd);
                    }
                    let score = dot * a.scale - recency_pen;
                    let old_m = m_arr[g];
                    let new_m = if score > old_m { score } else { old_m };
                    let alpha = if old_m.is_finite() {
                        (old_m - new_m).exp()
                    } else {
                        0.0
                    };
                    let w = (score - new_m).exp();
                    l_arr[g] = l_arr[g] * alpha + w;
                    let oh = o_had.as_mut_ptr().add(g * hd);
                    if alpha == 0.0 {
                        std::ptr::write_bytes(oh, 0, hd);
                        nsimd::axpy_f32(oh, v_had.as_ptr(), w, hd);
                    } else {
                        if alpha != 1.0 {
                            nsimd::vec_scale(oh, alpha, hd);
                        }
                        nsimd::axpy_f32(oh, v_had.as_ptr(), w, hd);
                    }
                    m_arr[g] = new_m;
                }
            }
        }

        for g in 0..group {
            let qh = kvh * group + g;
            let dst = a.out.add(t * qdim + qh * hd);
            let denom = l_arr[g];
            if denom > 0.0 {
                let inv_l = denom.recip();
                if !a.tier_mass_out.is_null() && t + 1 == a.n_tokens {
                    *a.tier_mass_out.add(qh) = [
                        tier_l[g][0] * inv_l,
                        tier_l[g][1] * inv_l,
                        tier_l[g][2] * inv_l,
                    ];
                }
                let oh = &mut o_had[g * hd..(g + 1) * hd];
                nsimd::vec_scale(oh.as_mut_ptr(), inv_l, hd);
                if dkv.hadamard {
                    wht_inplace(oh);
                }
                std::ptr::copy_nonoverlapping(oh.as_ptr(), dst, hd);
            } else {
                if !a.tier_mass_out.is_null() && t + 1 == a.n_tokens {
                    *a.tier_mass_out.add(qh) = [0.0; 3];
                }
                std::ptr::write_bytes(dst, 0, hd);
            }
        }
        task += nthreads;
    }
}

struct DirectSplitKJob {
    base: DirectAttnJob,
    splits: usize,
    part_m: *mut f32,
    part_l: *mut f32,
    part_tier: *mut f32,
    part_o: *mut f32,
}

unsafe fn direct_attn_splitk_worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let sj = &*(ptr as *const DirectSplitKJob);
    let a = &sj.base;
    let dkv = &*a.dkv;
    let splits = sj.splits;
    let kvh_n = a.n_kv_heads;
    let total_tasks = kvh_n * splits;
    let group = a.n_heads / kvh_n;
    let hd = a.head_dim;
    let kv_dim = kvh_n * hd;
    let rope_half = hd / 2;
    let kv_li = dkv.kv_layer_for(a.li);
    let bk_layer = dkv.b_k.as_ptr().add(kv_li * kv_dim);

    let q_pos = *a.pos;
    let ln = *a.lane as usize;
    let ll = ln * dkv.n_layers + kv_li;
    let n_slots = dkv.stored_len[ll];
    let base_slot = ll * dkv.max_slots;

    let mut q_had = [0.0f32; 8 * 256];
    let mut qb_cos = [0.0f32; 8 * 128];
    let mut qb_sin = [0.0f32; 8 * 128];
    let mut m_arr = [f32::NEG_INFINITY; 8];
    let mut l_arr = [0.0f32; 8];
    let mut tier_l = [[0.0f32; 3]; 8];
    let mut o_had = [0.0f32; 8 * 256];
    let mut cached_kvh = usize::MAX;

    let mut task = tid;
    while task < total_tasks {
        let kvh = task / splits;
        let sp = task % splits;
        let s_start = (n_slots * sp) / splits;
        let s_end = (n_slots * (sp + 1)) / splits;

        if kvh != cached_kvh {
            direct_prep_queries(
                a,
                dkv,
                bk_layer,
                0,
                kvh,
                group,
                hd,
                &mut q_had[..group * hd],
                &mut qb_cos[..group * rope_half],
                &mut qb_sin[..group * rope_half],
            );
            cached_kvh = kvh;
        }
        for g in 0..group {
            m_arr[g] = f32::NEG_INFINITY;
            l_arr[g] = 0.0;
            tier_l[g] = [0.0; 3];
        }
        o_had[..group * hd].fill(0.0);

        direct_scan_range_fast(
            a,
            dkv,
            kvh,
            q_pos,
            ll,
            base_slot,
            s_start,
            s_end,
            group,
            hd,
            &q_had[..group * hd],
            &qb_cos[..group * rope_half],
            &qb_sin[..group * rope_half],
            &mut m_arr[..group],
            &mut l_arr[..group],
            &mut tier_l[..group],
            &mut o_had[..group * hd],
            None,
        );

        let p_off = (kvh * splits + sp) * group;
        for g in 0..group {
            *sj.part_m.add(p_off + g) = m_arr[g];
            *sj.part_l.add(p_off + g) = l_arr[g];
            let pt = sj.part_tier.add((p_off + g) * 3);
            *pt = tier_l[g][0];
            *pt.add(1) = tier_l[g][1];
            *pt.add(2) = tier_l[g][2];
            std::ptr::copy_nonoverlapping(
                o_had.as_ptr().add(g * hd),
                sj.part_o.add((p_off + g) * hd),
                hd,
            );
        }
        task += nthreads;
    }
}

thread_local! {
    static DIRECT_SPLIT_SCRATCH: std::cell::RefCell<Vec<f32>> = std::cell::RefCell::new(Vec::new());
}

pub unsafe fn direct_turbo_attend(
    dkv: &DirectTurboKvState,
    m: &Model,
    li: usize,
    n_tokens: usize,
    pos: *const i32,
    lane: *const u8,
    q: *const f32,
    out: *mut f32,
    tier_mass_out: *mut [f32; 3],
    trace_out: *mut f32,
    trace_start: usize,
    trace_len: usize,
    window: i32,
    recency_rate: f32,
    pool: &Option<Pool>,
) {
    let scale = match m.scoring {
        Scoring::Angular => 1.0,
        Scoring::Dot | Scoring::LensDot => (m.head_dim as f32).sqrt().recip(),
    };
    let n_heads = m.n_heads as usize;
    let n_kv_heads = m.n_kv_heads as usize;
    let hd = m.head_dim as usize;
    let group = n_heads / n_kv_heads;
    let job = DirectAttnJob {
        dkv: dkv as *const DirectTurboKvState,
        li,
        n_tokens,
        n_heads,
        n_kv_heads,
        head_dim: hd,
        scoring: m.scoring,
        scale,
        window,
        recency_rate,
        pos,
        lane,
        q,
        out,
        tier_mass_out,
        trace_out,
        trace_start,
        trace_len,
    };
    if let Some(p) = pool.as_ref() {
        let nthreads = p.threads();
        if trace_out.is_null() && n_tokens == 1 && n_kv_heads < nthreads && group <= 8 && hd <= 256 {
            let kv_li = dkv.kv_layer_for(li);
            let ln = *lane as usize;
            let n_slots = dkv.stored_len[ln * dkv.n_layers + kv_li];
            if n_slots >= 64 {
                let splits = (nthreads / n_kv_heads).clamp(2, 4);
                let total_parts = n_kv_heads * splits * group;
                let need = total_parts * (5 + hd);
                DIRECT_SPLIT_SCRATCH.with(|cell| {
                    let mut buf = cell.borrow_mut();
                    if buf.len() < need {
                        buf.resize(need, 0.0);
                    }
                    let base = buf.as_mut_ptr();
                    let part_m = base;
                    let part_l = base.add(total_parts);
                    let part_tier = base.add(total_parts * 2);
                    let part_o = base.add(total_parts * 5);
                    let sj = DirectSplitKJob {
                        base: job,
                        splits,
                        part_m,
                        part_l,
                        part_tier,
                        part_o,
                    };
                    p.parallel(
                        direct_attn_splitk_worker,
                        &sj as *const DirectSplitKJob as *const u8,
                    );
                    let mut merged = [0.0f32; 256];
                    for kvh in 0..n_kv_heads {
                        for g in 0..group {
                            let qh = kvh * group + g;
                            let dst = out.add(qh * hd);
                            let mut m_max = f32::NEG_INFINITY;
                            for sp in 0..splits {
                                let v = *part_m.add((kvh * splits + sp) * group + g);
                                if v > m_max {
                                    m_max = v;
                                }
                            }
                            if !m_max.is_finite() {
                                if !tier_mass_out.is_null() {
                                    *tier_mass_out.add(qh) = [0.0; 3];
                                }
                                std::ptr::write_bytes(dst, 0, hd);
                                continue;
                            }
                            merged[..hd].fill(0.0);
                            let mut l_tot = 0.0f32;
                            let mut t_tot = [0.0f32; 3];
                            for sp in 0..splits {
                                let idx = (kvh * splits + sp) * group + g;
                                let ms = *part_m.add(idx);
                                let ls = *part_l.add(idx);
                                if ls > 0.0 && ms.is_finite() {
                                    let corr = (ms - m_max).exp();
                                    l_tot += ls * corr;
                                    let pt = part_tier.add(idx * 3);
                                    t_tot[0] += *pt * corr;
                                    t_tot[1] += *pt.add(1) * corr;
                                    t_tot[2] += *pt.add(2) * corr;
                                    nsimd::axpy_f32(
                                        merged.as_mut_ptr(),
                                        part_o.add(idx * hd),
                                        corr,
                                        hd,
                                    );
                                }
                            }
                            if l_tot > 0.0 {
                                let inv_l = l_tot.recip();
                                if !tier_mass_out.is_null() {
                                    *tier_mass_out.add(qh) = [
                                        t_tot[0] * inv_l,
                                        t_tot[1] * inv_l,
                                        t_tot[2] * inv_l,
                                    ];
                                }
                                nsimd::vec_scale(merged.as_mut_ptr(), inv_l, hd);
                                if dkv.hadamard {
                                    wht_inplace(&mut merged[..hd]);
                                }
                                std::ptr::copy_nonoverlapping(merged.as_ptr(), dst, hd);
                            } else {
                                if !tier_mass_out.is_null() {
                                    *tier_mass_out.add(qh) = [0.0; 3];
                                }
                                std::ptr::write_bytes(dst, 0, hd);
                            }
                        }
                    }
                });
                return;
            }
        }
        p.parallel(direct_attn_worker, &job as *const DirectAttnJob as *const u8);
    } else {
        direct_attn_worker(&job as *const DirectAttnJob as *const u8, 0, 1);
    }
}
