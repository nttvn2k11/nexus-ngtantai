use crate::model::tokenizer::{NX_TOKEN_ENDOFTEXT, NX_TOKEN_IM_END};

const NX_TOKEN_NL: usize = 198;
const NX_TOKEN_NL2: usize = 271;

#[derive(Clone, Copy, Debug)]
pub struct SamplerParams {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub repetition_last_n: i32,
    pub seed: u64,
    pub min_tokens: i32,
    pub eos_bias: f32,
    pub newline_bias: f32,
}

impl Default for SamplerParams {
    fn default() -> Self {
        sampler_defaults()
    }
}

pub fn sampler_defaults() -> SamplerParams {
    SamplerParams {
        temperature: 0.0,
        top_k: 40,
        top_p: 0.95,
        min_p: 0.05,
        repetition_penalty: 1.05,
        repetition_last_n: 64,
        seed: 0,
        min_tokens: 0,
        eos_bias: 0.0,
        newline_bias: 0.0,
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

fn uniform01(state: &mut u64) -> f64 {
    let v = splitmix64(state);
    (v >> 11) as f64 * (1.0 / 9007199254740992.0)
}

fn apply_repetition(logits: &mut [f32], p: &SamplerParams, history: &[i32], seen: &mut [u64]) {
    let n = logits.len();
    if history.is_empty() || p.repetition_penalty <= 1.0 {
        return;
    }
    let n_history = history.len();
    let mut start = n_history as i64 - p.repetition_last_n as i64;
    if p.repetition_last_n <= 0 || start < 0 {
        start = 0;
    }
    let start = start as usize;

    for i in start..n_history {
        let tok = history[i];
        if tok < 0 || tok as usize >= n {
            continue;
        }
        let t = tok as usize;
        let word = t / 64;
        let mask = 1u64 << (t % 64);
        if seen[word] & mask != 0 {
            continue;
        }
        seen[word] |= mask;
        if logits[t] > 0.0 {
            logits[t] /= p.repetition_penalty;
        } else {
            logits[t] *= p.repetition_penalty;
        }
    }
    for i in start..n_history {
        let tok = history[i];
        if tok >= 0 && (tok as usize) < n {
            seen[tok as usize / 64] = 0;
        }
    }
}

#[inline]
fn needs_logit_guards(p: &SamplerParams, history: &[i32]) -> bool {
    (p.min_tokens > 0 && (history.len() as i32) < p.min_tokens)
        || p.eos_bias != 0.0
        || p.newline_bias != 0.0
}

fn apply_logit_guards(logits: &mut [f32], p: &SamplerParams, history: &[i32]) {
    let n = logits.len();
    let suppress_eos = p.min_tokens > 0 && (history.len() as i32) < p.min_tokens;
    for eos in [NX_TOKEN_IM_END as usize, NX_TOKEN_ENDOFTEXT as usize] {
        if eos < n {
            if suppress_eos {
                logits[eos] = f32::NEG_INFINITY;
            } else if p.eos_bias != 0.0 {
                logits[eos] += p.eos_bias;
            }
        }
    }
    if p.newline_bias != 0.0 {
        let prev_is_nl = matches!(
            history.last().copied(),
            Some(t) if t == NX_TOKEN_NL as i32 || t == NX_TOKEN_NL2 as i32
        );
        if !prev_is_nl {
            if NX_TOKEN_NL < n {
                logits[NX_TOKEN_NL] += p.newline_bias;
            }
            if NX_TOKEN_NL2 < n {
                logits[NX_TOKEN_NL2] += 0.5 * p.newline_bias;
            }
        }
    }
}

#[inline]
fn argmax_logits(logits: &[f32]) -> i32 {
    unsafe { crate::core::kernels::argmax_f32(logits.as_ptr(), logits.len()) as i32 }
}

pub struct SampleBuf {
    work: Vec<f32>,
    cand: Vec<(i32, f32)>,
    seen: Vec<u64>,
}

impl SampleBuf {
    pub fn new(vocab: usize) -> SampleBuf {
        SampleBuf {
            work: vec![0.0f32; vocab],
            cand: Vec::with_capacity(512),
            seen: vec![0u64; (vocab + 63) / 64],
        }
    }
}

pub fn sample_buf(
    logits: &[f32],
    p: &SamplerParams,
    history: &[i32],
    rng: &mut u64,
    buf: &mut SampleBuf,
) -> i32 {
    let n = logits.len();
    if n == 0 {
        return 0;
    }
    let need_rep = !history.is_empty() && p.repetition_penalty > 1.0;
    let need_guards = needs_logit_guards(p, history);
    let src: &[f32] = if need_rep || need_guards {
        let work = &mut buf.work[..n];
        work.copy_from_slice(&logits[..n]);
        if need_rep {
            apply_repetition(work, p, history, &mut buf.seen);
        }
        if need_guards {
            apply_logit_guards(work, p, history);
        }
        work
    } else {
        &logits[..n]
    };
    if p.temperature <= 0.0 {
        return argmax_logits(src);
    }

    let mut k = p.top_k;
    if k <= 0 || k > 512 {
        k = 256;
    }
    if k as usize > n {
        k = n as i32;
    }
    let k = k as usize;

    buf.cand.clear();
    for (i, &v) in src.iter().enumerate() {
        if buf.cand.len() < k {
            buf.cand.push((i as i32, v));
        } else if v > buf.cand[k - 1].1 {
            buf.cand[k - 1] = (i as i32, v);
        } else {
            continue;
        }
        let mut j = buf.cand.len() - 1;
        while j > 0 && buf.cand[j - 1].1 < buf.cand[j].1 {
            buf.cand.swap(j - 1, j);
            j -= 1;
        }
    }
    if p.temperature != 1.0 {
        let inv = 1.0f32 / p.temperature;
        for c in buf.cand.iter_mut() {
            c.1 *= inv;
        }
    }

    let maxlogit = buf.cand[0].1;
    let mut sum = 0.0f64;
    for c in buf.cand.iter_mut() {
        c.1 = (c.1 - maxlogit).exp();
        sum += c.1 as f64;
    }
    for c in buf.cand.iter_mut() {
        c.1 = (c.1 as f64 / sum) as f32;
    }

    let mut n_cand = buf.cand.len();
    if p.min_p > 0.0 {
        let threshold = p.min_p * buf.cand[0].1;
        let keep = buf.cand.iter().filter(|c| c.1 >= threshold).count();
        if keep > 0 {
            n_cand = keep;
        }
    }
    if p.top_p > 0.0 && p.top_p < 1.0 {
        let mut acc = 0.0f64;
        let mut keep = 0usize;
        for c in buf.cand.iter() {
            acc += c.1 as f64;
            keep += 1;
            if acc >= p.top_p as f64 {
                break;
            }
        }
        if keep > 0 {
            n_cand = keep;
        }
    }

    let mut acc = 0.0f64;
    for c in buf.cand.iter().take(n_cand) {
        acc += c.1 as f64;
    }
    if acc <= 0.0 {
        return buf.cand[0].0;
    }
    let r = uniform01(rng) * acc;
    acc = 0.0;
    for c in buf.cand.iter().take(n_cand) {
        acc += c.1 as f64;
        if r <= acc {
            return c.0;
        }
    }
    buf.cand[0].0
}

pub fn sample(logits: &[f32], p: &SamplerParams, history: &[i32], rng: &mut u64) -> i32 {
    let n = logits.len();
    if n == 0 {
        return 0;
    }
    let need_rep = !history.is_empty() && p.repetition_penalty > 1.0;
    let need_guards = needs_logit_guards(p, history);
    let mut work: Vec<f32>;
    let src: &[f32] = if need_rep || need_guards {
        work = logits.to_vec();
        if need_rep {
            let mut seen: Vec<u64> = vec![0u64; (n + 63) / 64];
            apply_repetition(&mut work, p, history, &mut seen);
        }
        if need_guards {
            apply_logit_guards(&mut work, p, history);
        }
        &work
    } else {
        logits
    };
    if p.temperature <= 0.0 {
        return argmax_logits(src);
    }

    let mut k = p.top_k;
    if k <= 0 || k > 512 {
        k = 256;
    }
    if k as usize > n {
        k = n as i32;
    }
    let k = k as usize;

    let mut cand: Vec<(i32, f32)> = Vec::with_capacity(k);
    for (i, &v) in src.iter().enumerate() {
        if cand.len() < k {
            cand.push((i as i32, v));
        } else if v > cand[k - 1].1 {
            cand[k - 1] = (i as i32, v);
        } else {
            continue;
        }
        let mut j = cand.len() - 1;
        while j > 0 && cand[j - 1].1 < cand[j].1 {
            cand.swap(j - 1, j);
            j -= 1;
        }
    }
    if p.temperature != 1.0 {
        let inv = 1.0f32 / p.temperature;
        for c in cand.iter_mut() {
            c.1 *= inv;
        }
    }

    let maxlogit = cand[0].1;
    let mut sum = 0.0f64;
    for c in cand.iter_mut() {
        c.1 = (c.1 - maxlogit).exp();
        sum += c.1 as f64;
    }
    for c in cand.iter_mut() {
        c.1 = (c.1 as f64 / sum) as f32;
    }

    let mut n_cand = cand.len();
    if p.min_p > 0.0 {
        let threshold = p.min_p * cand[0].1;
        let keep = cand.iter().filter(|c| c.1 >= threshold).count();
        if keep > 0 {
            n_cand = keep;
        }
    }
    if p.top_p > 0.0 && p.top_p < 1.0 {
        let mut acc = 0.0f64;
        let mut keep = 0usize;
        for c in cand.iter() {
            acc += c.1 as f64;
            keep += 1;
            if acc >= p.top_p as f64 {
                break;
            }
        }
        if keep > 0 {
            n_cand = keep;
        }
    }

    let mut acc = 0.0f64;
    for c in cand.iter().take(n_cand) {
        acc += c.1 as f64;
    }
    if acc <= 0.0 {
        return cand[0].0;
    }
    let r = uniform01(rng) * acc;
    acc = 0.0;
    for c in cand.iter().take(n_cand) {
        acc += c.1 as f64;
        if r <= acc {
            return c.0;
        }
    }
    cand[0].0
}

#[allow(dead_code)]
fn _unused(p: &SamplerParams) -> bool {
    p.temperature.is_finite()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_tokens_and_eos_bias_guard() {
        let vocab = (NX_TOKEN_IM_END as usize) + 16;
        let mut logits = vec![-5.0f32; vocab];
        logits[NX_TOKEN_IM_END as usize] = 10.0;
        logits[42] = 7.5;
        let mut sbuf = SampleBuf::new(vocab);
        let mut rng = 1u64;

        let mut p = sampler_defaults();
        assert_eq!(sample_buf(&logits, &p, &[], &mut rng, &mut sbuf), NX_TOKEN_IM_END);

        p.min_tokens = 3;
        assert_eq!(sample_buf(&logits, &p, &[1, 2], &mut rng, &mut sbuf), 42);
        assert_eq!(sample_buf(&logits, &p, &[1, 2, 3], &mut rng, &mut sbuf), NX_TOKEN_IM_END);

        p.min_tokens = 0;
        p.eos_bias = -3.0;
        assert_eq!(sample_buf(&logits, &p, &[1, 2, 3], &mut rng, &mut sbuf), 42);
    }

    #[test]
    fn newline_bias_does_not_stack_consecutively() {
        let vocab = 512;
        let mut logits = vec![-5.0f32; vocab];
        logits[10] = 5.0;
        logits[NX_TOKEN_NL] = 4.0;
        let mut sbuf = SampleBuf::new(vocab);
        let mut rng = 1u64;

        let mut p = sampler_defaults();
        p.newline_bias = 1.5;
        assert_eq!(sample_buf(&logits, &p, &[7], &mut rng, &mut sbuf), NX_TOKEN_NL as i32);
        assert_eq!(sample_buf(&logits, &p, &[NX_TOKEN_NL as i32], &mut rng, &mut sbuf), 10);
    }
}
