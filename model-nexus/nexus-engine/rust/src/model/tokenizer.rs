use crate::error::{NxError, NxResult};
use crate::gguf::gguf::{Gguf, GgufValue};
use hashbrown::HashMap;
use smallvec::SmallVec;

type VocabMap = HashMap<Box<[u8]>, u32, ahash::RandomState>;

#[inline]
fn vocab_map(cap: usize) -> VocabMap {
    HashMap::with_capacity_and_hasher(cap, ahash::RandomState::new())
}

type PreBytes = SmallVec<[u8; 64]>;
type Syms = SmallVec<[(u32, u32); 64]>;

const SPECIAL_PREFIX: u8 = b'<';

pub const NX_TOKEN_IM_END: i32 = 151645;
pub const NX_TOKEN_IM_START: i32 = 151644;
pub const NX_TOKEN_ENDOFTEXT: i32 = 151643;

struct Special {
    text: &'static [u8],
    id: i32,
}

static SPECIALS: &[Special] = &[
    Special {
        text: b"<|endoftext|>",
        id: 151643,
    },
    Special {
        text: b"<|im_start|>",
        id: 151644,
    },
    Special {
        text: b"<|im_end|>",
        id: 151645,
    },
    Special {
        text: b"<|object_ref_start|>",
        id: 151646,
    },
    Special {
        text: b"<|object_ref_end|>",
        id: 151647,
    },
    Special {
        text: b"<|box_start|>",
        id: 151648,
    },
    Special {
        text: b"<|box_end|>",
        id: 151649,
    },
    Special {
        text: b"<|quad_start|>",
        id: 151650,
    },
    Special {
        text: b"<|quad_end|>",
        id: 151651,
    },
    Special {
        text: b"<|vision_start|>",
        id: 151652,
    },
    Special {
        text: b"<|vision_end|>",
        id: 151653,
    },
    Special {
        text: b"<|vision_pad|>",
        id: 151654,
    },
    Special {
        text: b"<|image_pad|>",
        id: 151655,
    },
    Special {
        text: b"<|video_pad|>",
        id: 151656,
    },
    Special {
        text: b"<tool_call>",
        id: 151657,
    },
    Special {
        text: b"</tool_call>",
        id: 151658,
    },
    Special {
        text: b"<|fim_prefix|>",
        id: 151659,
    },
    Special {
        text: b"<|fim_middle|>",
        id: 151660,
    },
    Special {
        text: b"<|fim_suffix|>",
        id: 151661,
    },
    Special {
        text: b"<|fim_pad|>",
        id: 151662,
    },
    Special {
        text: b"<|repo_name|>",
        id: 151663,
    },
    Special {
        text: b"<|file_sep|>",
        id: 151664,
    },
];

pub struct Tokenizer {
    tokens: Vec<Vec<u8>>,
    merge_rank: Vec<i32>,
    hash: VocabMap,
    byte_token: [i32; 256],
    n_vocab: u32,
}

fn fnv1a(s: &[u8]) -> u64 {
    let mut h = 1469598103934665603u64;
    for &b in s {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

fn utf8_put(cp: u32, dst: &mut PreBytes) {
    if cp < 0x80 {
        dst.push(cp as u8);
    } else if cp < 0x800 {
        dst.push((0xC0 | (cp >> 6)) as u8);
        dst.push((0x80 | (cp & 0x3F)) as u8);
    } else if cp < 0x10000 {
        dst.push((0xE0 | (cp >> 12)) as u8);
        dst.push((0x80 | ((cp >> 6) & 0x3F)) as u8);
        dst.push((0x80 | (cp & 0x3F)) as u8);
    } else {
        dst.push((0xF0 | (cp >> 18)) as u8);
        dst.push((0x80 | ((cp >> 12) & 0x3F)) as u8);
        dst.push((0x80 | ((cp >> 6) & 0x3F)) as u8);
        dst.push((0x80 | (cp & 0x3F)) as u8);
    }
}

fn utf8_get(s: &[u8]) -> (u32, u32) {
    let c = s[0];
    if c < 0x80 {
        return (c as u32, 1);
    }
    if (c & 0xE0) == 0xC0 && s.len() >= 2 {
        return (((c as u32 & 0x1F) << 6) | (s[1] as u32 & 0x3F), 2);
    }
    if (c & 0xF0) == 0xE0 && s.len() >= 3 {
        return (
            ((c as u32 & 0x0F) << 12) | ((s[1] as u32 & 0x3F) << 6) | (s[2] as u32 & 0x3F),
            3,
        );
    }
    if (c & 0xF8) == 0xF0 && s.len() >= 4 {
        return (
            ((c as u32 & 0x07) << 18)
                | ((s[1] as u32 & 0x3F) << 12)
                | ((s[2] as u32 & 0x3F) << 6)
                | (s[3] as u32 & 0x3F),
            4,
        );
    }
    (0xFFFD, 1)
}

fn build_byte_tables() -> ([u32; 256], [i32; 512]) {
    let mut used = [false; 256];
    let mut byte_to_cp = [0u32; 256];
    let mut b = 33usize;
    while b <= 126 {
        used[b] = true;
        byte_to_cp[b] = b as u32;
        b += 1;
    }
    b = 161;
    while b <= 172 {
        used[b] = true;
        byte_to_cp[b] = b as u32;
        b += 1;
    }
    b = 174;
    while b <= 255 {
        used[b] = true;
        byte_to_cp[b] = b as u32;
        b += 1;
    }
    let mut n = 0u32;
    for b in 0..256 {
        if !used[b] {
            byte_to_cp[b] = 256 + n;
            n += 1;
        }
    }
    let mut cp_to_byte = [-1i32; 512];
    for b in 0..256 {
        if byte_to_cp[b] < 512 {
            cp_to_byte[byte_to_cp[b] as usize] = b as i32;
        }
    }
    (byte_to_cp, cp_to_byte)
}

fn byte_tables() -> &'static ([u32; 256], [i32; 512]) {
    static TABLES: std::sync::OnceLock<([u32; 256], [i32; 512])> = std::sync::OnceLock::new();
    TABLES.get_or_init(build_byte_tables)
}

impl Tokenizer {
    fn lookup(&self, s: &[u8]) -> Option<i32> {
        self.hash.get(s).map(|v| *v as i32)
    }

    fn encode_pretoken(&self, bytes: &[u8], out: &mut Vec<i32>) {
        let (byte_to_cp, _cp_to_byte) = byte_tables();
        let mut enc: PreBytes = PreBytes::with_capacity(bytes.len() * 2 + 1);
        for &byte in bytes {
            utf8_put(byte_to_cp[byte as usize], &mut enc);
        }
        if enc.is_empty() {
            return;
        }
        let mut syms: Syms = Syms::new();
        let mut off = 0usize;
        while off < enc.len() {
            let (_, adv) = utf8_get(&enc[off..]);
            syms.push((off as u32, adv));
            off += adv as usize;
        }
        loop {
            let mut best: i32 = -1;
            let mut best_rank: i32 = 0x7FFF_FFFF;
            for k in 0..syms.len().saturating_sub(1) {
                let start = syms[k].0 as usize;
                let len = syms[k].1 as usize + syms[k + 1].1 as usize;
                if let Some(id) = self.lookup(&enc[start..start + len]) {
                    let r = self.merge_rank[id as usize];
                    if r >= 0 && r < best_rank {
                        best_rank = r;
                        best = k as i32;
                    }
                }
            }
            if best < 0 {
                break;
            }
            let b = best as usize;
            syms[b].1 += syms[b + 1].1;
            syms.remove(b + 1);
        }
        for i in 0..syms.len() {
            let start = syms[i].0 as usize;
            let len = syms[i].1 as usize;
            match self.lookup(&enc[start..start + len]) {
                Some(id) => out.push(id),
                None => {
                    let end = start + len;
                    let mut o = start;
                    while o < end {
                        let (cp, adv) = utf8_get(&enc[o..end]);
                        let bid = if (cp as usize) < 512 {
                            self.byte_token[cp as usize]
                        } else {
                            -1
                        };
                        if bid >= 0 {
                            out.push(bid);
                        }
                        o += adv as usize;
                    }
                }
            }
        }
    }

    fn special_at(&self, s: &[u8]) -> Option<(i32, usize)> {
        for sp in SPECIALS {
            if s.len() >= sp.text.len() && &s[..sp.text.len()] == sp.text {
                return Some((sp.id, sp.text.len()));
            }
        }
        None
    }

    fn is_letter(c: u8) -> bool {
        (c >= b'A' && c <= b'Z') || (c >= b'a' && c <= b'z') || c >= 0x80
    }
    fn is_digit(c: u8) -> bool {
        c.is_ascii_digit()
    }
    fn is_space(c: u8) -> bool {
        matches!(c, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
    }
    fn is_newline(c: u8) -> bool {
        c == b'\n' || c == b'\r'
    }

    fn contraction_len(s: &[u8]) -> usize {
        if s.len() < 2 || s[0] != b'\'' {
            return 0;
        }
        if s.len() >= 3 {
            let a = s[1].to_ascii_lowercase();
            let b = s[2].to_ascii_lowercase();
            if (a == b'r' && b == b'e') || (a == b'v' && b == b'e') {
                return 3;
            }
        }
        let a = s[1].to_ascii_lowercase();
        if matches!(a, b's' | b't' | b'm' | b'd') {
            return 2;
        }
        if a == b'l' && s.len() >= 3 && s[2].to_ascii_lowercase() == b'l' {
            return 3;
        }
        0
    }

    fn emit_pretokens(&self, s: &[u8], out: &mut Vec<i32>) {
        let n = s.len();
        let mut i = 0usize;
        while i < n {
            let c = s[i];
            let start = i;
            if c == b'\'' && Self::contraction_len(&s[i..]) > 0 {
                i += Self::contraction_len(&s[i..]);
            } else if Self::is_letter(c) {
                while i < n && Self::is_letter(s[i]) {
                    i += 1;
                }
            } else if Self::is_digit(c) {
                i += 1;
            } else if Self::is_space(c) {
                let ws_start = i;
                let mut has_newline = false;
                while i < n && Self::is_space(s[i]) {
                    if Self::is_newline(s[i]) {
                        has_newline = true;
                    }
                    i += 1;
                }
                if !has_newline && i < n {
                    let next = s[i];
                    if Self::is_letter(next)
                        || (!Self::is_space(next)
                            && !Self::is_digit(next)
                            && !Self::is_newline(next))
                    {
                        let ws_len = i - ws_start;
                        if ws_len > 1 {
                            self.encode_pretoken(&s[ws_start..ws_start + ws_len - 1], out);
                        }
                        let st = ws_start + ws_len - 1;
                        i = st + 1;
                        if i < n && Self::is_letter(s[i]) {
                            i += 1;
                            while i < n && Self::is_letter(s[i]) {
                                i += 1;
                            }
                        } else {
                            i += 1;
                            while i < n
                                && !Self::is_space(s[i])
                                && !Self::is_letter(s[i])
                                && !Self::is_digit(s[i])
                            {
                                i += 1;
                            }
                            while i < n && Self::is_newline(s[i]) {
                                i += 1;
                            }
                        }
                    }
                }
            } else {
                let sym_start = i;
                while i < n
                    && !Self::is_space(s[i])
                    && !Self::is_letter(s[i])
                    && !Self::is_digit(s[i])
                {
                    i += 1;
                }
                if i - sym_start == 1 && i < n && Self::is_letter(s[i]) {
                    i += 1;
                    while i < n && Self::is_letter(s[i]) {
                        i += 1;
                    }
                } else {
                    while i < n && Self::is_newline(s[i]) {
                        i += 1;
                    }
                }
            }
            if i == start {
                i += 1;
            }
            self.encode_pretoken(&s[start..i], out);
        }
    }

    pub fn encode(&self, text: &[u8], add_special: bool) -> Vec<i32> {
        let mut out = Vec::new();
        let n = text.len();
        if !add_special {
            self.emit_pretokens(text, &mut out);
            return out;
        }
        let mut i = 0usize;
        while i < n {
            if let Some((id, len)) = self.special_at(&text[i..]) {
                out.push(id);
                i += len;
                continue;
            }
            let mut scan = i;
            let stop = loop {
                match memchr::memchr(SPECIAL_PREFIX, &text[scan..]) {
                    Some(k) => {
                        let p = scan + k;
                        if self.special_at(&text[p..]).is_some() {
                            break p;
                        }
                        scan = p + 1;
                        if scan >= n {
                            break n;
                        }
                    }
                    None => break n,
                }
            };
            if stop > i {
                self.emit_pretokens(&text[i..stop], &mut out);
            }
            i = stop;
        }
        out
    }

    pub fn token(&self, id: i32) -> Option<&[u8]> {
        if id < 0 {
            return None;
        }
        if (id as usize) < self.tokens.len() {
            return Some(&self.tokens[id as usize]);
        }
        for sp in SPECIALS {
            if sp.id == id {
                return Some(sp.text);
            }
        }
        None
    }

    fn decode_to(&self, ids: &[i32]) -> Vec<u8> {
        let (_byte_to_cp, cp_to_byte) = byte_tables();
        let mut buf = Vec::new();
        for &id in ids {
            let tok = match self.token(id) {
                Some(t) => t,
                None => continue,
            };
            let mut off = 0usize;
            while off < tok.len() {
                let (cp, adv) = utf8_get(&tok[off..]);
                let b = if (cp as usize) < 512 {
                    cp_to_byte[cp as usize]
                } else {
                    -1
                };
                if b >= 0 {
                    buf.push(b as u8);
                } else {
                    for k in 0..adv as usize {
                        buf.push(tok[off + k]);
                    }
                }
                off += adv as usize;
            }
        }
        buf
    }

    pub fn decode_bytes(&self, ids: &[i32]) -> Vec<u8> {
        self.decode_to(ids)
    }

    pub fn decode(&self, ids: &[i32]) -> Vec<u8> {
        let mut v = self.decode_to(ids);
        v.push(0);
        v
    }

    pub fn vocab_size(&self) -> i32 {
        self.n_vocab as i32
    }

    pub fn from_gguf(g: &Gguf) -> NxResult<Tokenizer> {
        let tok_arr = match g.get_array("tokenizer.ggml.tokens") {
            Some(GgufValue::Arr { items, .. }) => items,
            _ => {
                return Err(NxError::format(
                    "GGUF has no tokenizer.ggml.tokens string array",
                ))
            }
        };
        let merge_arr = match g.get_array("tokenizer.ggml.merges") {
            Some(GgufValue::Arr { items, .. }) => items,
            _ => {
                return Err(NxError::format(
                    "GGUF has no tokenizer.ggml.merges string array",
                ))
            }
        };

        let mut tokens: Vec<Vec<u8>> = Vec::with_capacity(tok_arr.len());
        for it in tok_arr {
            match it {
                GgufValue::Str(s) => tokens.push(s.clone()),
                _ => {
                    return Err(NxError::format(
                        "tokenizer.ggml.tokens must be a string array",
                    ))
                }
            }
        }
        let mut merges: Vec<Vec<u8>> = Vec::with_capacity(merge_arr.len());
        for it in merge_arr {
            match it {
                GgufValue::Str(s) => merges.push(s.clone()),
                GgufValue::Arr { items, .. } => {
                    let parts: Vec<&Vec<u8>> = items
                        .iter()
                        .filter_map(|x| match x {
                            GgufValue::Str(s) => Some(s),
                            _ => None,
                        })
                        .collect();
                    if parts.len() != items.len() || parts.len() != 2 {
                        return Err(NxError::format(
                            "tokenizer.ggml.merges must be a string array",
                        ));
                    }
                    let mut joined = Vec::with_capacity(parts[0].len() + 1 + parts[1].len());
                    joined.extend_from_slice(parts[0]);
                    joined.push(b' ');
                    joined.extend_from_slice(parts[1]);
                    merges.push(joined);
                }
                _ => {
                    return Err(NxError::format(
                        "tokenizer.ggml.merges must be a string array",
                    ))
                }
            }
        }

        let n_tokens = tokens.len();
        if n_tokens == 0 {
            return Err(NxError::format("empty tokenizer vocabulary"));
        }
        let mut merge_rank = vec![-1i32; n_tokens];
        let mut hash: VocabMap = vocab_map(n_tokens * 2);
        for (i, t) in tokens.iter().enumerate() {
            if !t.is_empty() {
                hash.insert(t.clone().into_boxed_slice(), i as u32);
            }
        }

        let mut byte_token = [-1i32; 256];
        let (byte_to_cp, _cp_to_byte) = byte_tables();
        for b in 0..256usize {
            let mut buf = PreBytes::new();
            utf8_put(byte_to_cp[b], &mut buf);
            byte_token[b] = hash.get(&buf[..]).map(|v| *v as i32).unwrap_or(-1);
        }

        for (i, rule) in merges.iter().enumerate() {
            let sp = match rule.iter().position(|&c| c == b' ') {
                Some(p) => p,
                None => continue,
            };
            let left = sp;
            let right = rule.len() - sp - 1;
            if left + right >= 1024 {
                continue;
            }
            let mut joined = Vec::with_capacity(left + right);
            joined.extend_from_slice(&rule[..left]);
            joined.extend_from_slice(&rule[sp + 1..]);
            if let Some(&id) = hash.get(&joined[..]) {
                merge_rank[id as usize] = i as i32;
            }
        }

        Ok(Tokenizer {
            n_vocab: n_tokens as u32,
            tokens,
            merge_rank,
            hash,
            byte_token,
        })
    }
}

pub fn is_special_id(id: i32) -> bool {
    (151643..=151664).contains(&id)
}

#[allow(dead_code)]
fn _unused(s: &[u8]) -> u64 {
    let _ = fnv1a(s);
    let _ = NX_TOKEN_IM_START;
    0
}
