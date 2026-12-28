use crate::error::{NxError, NxResult, NX_GGUF_MAGIC};
use crate::platform::Mmap;

pub const NX_GGUF_MAX_KV: usize = 256;
pub const NX_GGUF_MAX_TENSORS: usize = 4096;

pub const GGUF_TYPE_U8: u32 = 0;
pub const GGUF_TYPE_I8: u32 = 1;
pub const GGUF_TYPE_U16: u32 = 2;
pub const GGUF_TYPE_I16: u32 = 3;
pub const GGUF_TYPE_U32: u32 = 4;
pub const GGUF_TYPE_I32: u32 = 5;
pub const GGUF_TYPE_F32: u32 = 6;
pub const GGUF_TYPE_BOOL: u32 = 7;
pub const GGUF_TYPE_STRING: u32 = 8;
pub const GGUF_TYPE_ARRAY: u32 = 9;
pub const GGUF_TYPE_U64: u32 = 10;
pub const GGUF_TYPE_I64: u32 = 11;
pub const GGUF_TYPE_F64: u32 = 12;

#[derive(Clone, Debug)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(Vec<u8>),
    U64(u64),
    I64(i64),
    F64(f64),
    Arr {
        elem_type: u32,
        items: Vec<GgufValue>,
    },
}

impl GgufValue {
    pub fn type_code(&self) -> u32 {
        match self {
            GgufValue::U8(_) => GGUF_TYPE_U8,
            GgufValue::I8(_) => GGUF_TYPE_I8,
            GgufValue::U16(_) => GGUF_TYPE_U16,
            GgufValue::I16(_) => GGUF_TYPE_I16,
            GgufValue::U32(_) => GGUF_TYPE_U32,
            GgufValue::I32(_) => GGUF_TYPE_I32,
            GgufValue::F32(_) => GGUF_TYPE_F32,
            GgufValue::Bool(_) => GGUF_TYPE_BOOL,
            GgufValue::Str(_) => GGUF_TYPE_STRING,
            GgufValue::U64(_) => GGUF_TYPE_U64,
            GgufValue::I64(_) => GGUF_TYPE_I64,
            GgufValue::F64(_) => GGUF_TYPE_F64,
            GgufValue::Arr { .. } => GGUF_TYPE_ARRAY,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GgufKv {
    pub key: String,
    pub value: GgufValue,
}

#[derive(Clone, Debug)]
pub struct GgufTensor {
    pub name: String,
    pub type_: u32,
    pub ndims: u32,
    pub dims: [u64; crate::error::NX_MAX_DIMS],
    pub offset: u64,
    pub data: *const u8,
    pub n_elements: u64,
    pub n_bytes: u64,
}

unsafe impl Send for GgufTensor {}
unsafe impl Sync for GgufTensor {}

pub struct Gguf {
    pub map: Mmap,
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub n_kv: u64,
    pub kv: Vec<GgufKv>,
    pub n_tensors: u64,
    pub tensors: Vec<GgufTensor>,
    tensor_index: hashbrown::HashMap<String, usize, ahash::RandomState>,
    kv_index: hashbrown::HashMap<String, usize, ahash::RandomState>,
}

struct Reader<'a> {
    base: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(base: &'a [u8]) -> Reader<'a> {
        Reader { base, pos: 0 }
    }
    fn take(&mut self, n: usize) -> bool {
        if n > self.base.len() || self.pos > self.base.len() - n {
            return false;
        }
        self.pos += n;
        true
    }
    fn u8(&mut self) -> Option<u8> {
        if !self.take(1) {
            return None;
        }
        Some(self.base[self.pos - 1])
    }
    fn u16(&mut self) -> Option<u16> {
        if !self.take(2) {
            return None;
        }
        Some(u16::from_le_bytes([
            self.base[self.pos - 2],
            self.base[self.pos - 1],
        ]))
    }
    fn u32(&mut self) -> Option<u32> {
        if !self.take(4) {
            return None;
        }
        let o = self.pos - 4;
        Some(u32::from_le_bytes([
            self.base[o],
            self.base[o + 1],
            self.base[o + 2],
            self.base[o + 3],
        ]))
    }
    fn u64(&mut self) -> Option<u64> {
        if !self.take(8) {
            return None;
        }
        let o = self.pos - 8;
        Some(u64::from_le_bytes([
            self.base[o],
            self.base[o + 1],
            self.base[o + 2],
            self.base[o + 3],
            self.base[o + 4],
            self.base[o + 5],
            self.base[o + 6],
            self.base[o + 7],
        ]))
    }
    fn str(&mut self) -> Option<&'a [u8]> {
        let len = self.u64()? as usize;
        if len > self.base.len() - self.pos {
            return None;
        }
        let s = &self.base[self.pos..self.pos + len];
        self.pos += len;
        Some(s)
    }
}

fn parse_typed(r: &mut Reader, type_: u32) -> NxResult<GgufValue> {
    Ok(match type_ {
        GGUF_TYPE_U8 => GgufValue::U8(r.u8().ok_or_else(|| NxError::format("truncated"))?),
        GGUF_TYPE_I8 => GgufValue::I8(r.u8().ok_or_else(|| NxError::format("truncated"))? as i8),
        GGUF_TYPE_U16 => GgufValue::U16(r.u16().ok_or_else(|| NxError::format("truncated"))?),
        GGUF_TYPE_I16 => {
            GgufValue::I16(r.u16().ok_or_else(|| NxError::format("truncated"))? as i16)
        }
        GGUF_TYPE_U32 => GgufValue::U32(r.u32().ok_or_else(|| NxError::format("truncated"))?),
        GGUF_TYPE_I32 => {
            GgufValue::I32(r.u32().ok_or_else(|| NxError::format("truncated"))? as i32)
        }
        GGUF_TYPE_F32 => GgufValue::F32(f32::from_bits(
            r.u32().ok_or_else(|| NxError::format("truncated"))?,
        )),
        GGUF_TYPE_BOOL => GgufValue::Bool(r.u8().ok_or_else(|| NxError::format("truncated"))? != 0),
        GGUF_TYPE_STRING => GgufValue::Str(
            r.str()
                .ok_or_else(|| NxError::format("truncated"))?
                .to_vec(),
        ),
        GGUF_TYPE_U64 => GgufValue::U64(r.u64().ok_or_else(|| NxError::format("truncated"))?),
        GGUF_TYPE_I64 => {
            GgufValue::I64(r.u64().ok_or_else(|| NxError::format("truncated"))? as i64)
        }
        GGUF_TYPE_F64 => GgufValue::F64(f64::from_bits(
            r.u64().ok_or_else(|| NxError::format("truncated"))?,
        )),
        GGUF_TYPE_ARRAY => {
            let atype = r.u32().ok_or_else(|| NxError::format("truncated"))?;
            let len = r.u64().ok_or_else(|| NxError::format("truncated"))?;
            if len > 20_000_000 {
                return Err(NxError::format("array too large"));
            }
            let mut items = Vec::with_capacity(len as usize);
            for _ in 0..len {
                items.push(parse_typed(r, atype)?);
            }
            GgufValue::Arr {
                elem_type: atype,
                items,
            }
        }
        _ => return Err(NxError::format("unsupported GGUF value type")),
    })
}

fn parse_value(r: &mut Reader) -> NxResult<GgufValue> {
    let type_ = r.u32().ok_or_else(|| NxError::format("truncated"))?;
    parse_typed(r, type_)
}

impl Gguf {
    pub fn open(path: &str) -> NxResult<Gguf> {
        let map = Mmap::open(path)?;
        let bytes = unsafe { std::slice::from_raw_parts(map.as_ptr(), map.len()) };

        let mut alignment: u64 = 32;
        let version;
        let n_kv;
        let mut kv: Vec<GgufKv> = Vec::new();
        let n_tensors;
        let mut tensors: Vec<GgufTensor> = Vec::new();

        let mut r = Reader::new(bytes);
        if bytes.len() < 24 {
            return Err(NxError::format("not a GGUF file (bad magic)"));
        }
        let magic = r.u32().unwrap();
        if magic != NX_GGUF_MAGIC {
            return Err(NxError::format("not a GGUF file (bad magic)"));
        }
        version = r
            .u32()
            .ok_or_else(|| NxError::format("truncated or corrupt GGUF header"))?;
        if !(2..=3).contains(&version) {
            return Err(NxError::format(format!(
                "unsupported GGUF version {}",
                version
            )));
        }
        let nt = r
            .u64()
            .ok_or_else(|| NxError::format("truncated or corrupt GGUF header"))?;
        let nkv = r
            .u64()
            .ok_or_else(|| NxError::format("truncated or corrupt GGUF header"))?;
        if nt > NX_GGUF_MAX_TENSORS as u64 || nkv > NX_GGUF_MAX_KV as u64 {
            return Err(NxError::format("truncated or corrupt GGUF header"));
        }
        n_tensors = nt;
        n_kv = nkv;

        kv.reserve(n_kv as usize);
        for _ in 0..n_kv {
            let key = r
                .str()
                .ok_or_else(|| NxError::format("truncated or corrupt GGUF header"))?;
            if key.is_empty() || key.len() > 1024 {
                return Err(NxError::format("truncated or corrupt GGUF header"));
            }
            let key_str = String::from_utf8_lossy(key).into_owned();
            let value = parse_value(&mut r).map_err(|_| {
                NxError::format(format!("corrupt GGUF value for key '{}'", key_str))
            })?;
            if key_str == "general.alignment" {
                if let GgufValue::U32(a) = value {
                    alignment = a as u64;
                    if a == 0 || (a & (a - 1)) != 0 {
                        return Err(NxError::format(format!(
                            "invalid GGUF alignment {}",
                            alignment
                        )));
                    }
                }
            }
            kv.push(GgufKv {
                key: key_str,
                value,
            });
        }

        tensors.reserve(n_tensors as usize);
        for _ in 0..n_tensors {
            let name_b = r
                .str()
                .ok_or_else(|| NxError::format("truncated or corrupt GGUF header"))?;
            if name_b.is_empty() || name_b.len() > 512 {
                return Err(NxError::format("truncated or corrupt GGUF header"));
            }
            let name = String::from_utf8_lossy(name_b).into_owned();
            let ndims = r
                .u32()
                .ok_or_else(|| NxError::format("truncated or corrupt GGUF header"))?;
            if ndims == 0 || ndims as usize > crate::error::NX_MAX_DIMS {
                return Err(NxError::format("truncated or corrupt GGUF header"));
            }
            let mut dims = [0u64; crate::error::NX_MAX_DIMS];
            for d in 0..ndims as usize {
                let dim = r
                    .u64()
                    .ok_or_else(|| NxError::format("truncated or corrupt GGUF header"))?;
                if dim == 0 {
                    return Err(NxError::format("truncated or corrupt GGUF header"));
                }
                dims[d] = dim;
            }
            let dtype = r
                .u32()
                .ok_or_else(|| NxError::format("truncated or corrupt GGUF header"))?;
            let offset = r
                .u64()
                .ok_or_else(|| NxError::format("truncated or corrupt GGUF header"))?;

            let dt = crate::core::dtype::DType::from_u32(dtype).ok_or_else(|| {
                NxError::format(format!("tensor '{}' has unsupported type {}", name, dtype))
            })?;
            let block = dt.type_block();
            let bsize = dt.type_size();
            if block <= 0 || bsize == 0 {
                return Err(NxError::format(format!(
                    "tensor '{}' has unsupported type {}",
                    name, dtype
                )));
            }
            let mut nelem: u64 = 1;
            for d in 0..ndims as usize {
                nelem *= dims[d];
            }
            if nelem % block as u64 != 0 {
                return Err(NxError::format(format!(
                    "tensor '{}' size not block-aligned",
                    name
                )));
            }
            let n_bytes = (nelem / block as u64) * bsize as u64;
            tensors.push(GgufTensor {
                name,
                type_: dtype,
                ndims,
                dims,
                offset,
                data: std::ptr::null(),
                n_elements: nelem,
                n_bytes,
            });
        }

        let align = alignment as usize;
        let data_off = (r.pos + align - 1) & !(align - 1);
        if data_off > bytes.len() {
            return Err(NxError::format("truncated or corrupt GGUF header"));
        }
        let data_offset = data_off as u64;

        let map_ptr = map.as_ptr();
        for t in tensors.iter_mut() {
            let off = data_offset as usize;
            let o = t.offset as usize;
            if o > bytes.len() - off || t.n_bytes as usize > bytes.len() - off - o {
                return Err(NxError::format(format!(
                    "tensor '{}' data out of bounds",
                    t.name
                )));
            }
            t.data = unsafe { map_ptr.add(off + o) };
        }

        let mut tensor_index = hashbrown::HashMap::with_capacity_and_hasher(
            tensors.len(),
            ahash::RandomState::new(),
        );
        for (i, t) in tensors.iter().enumerate() {
            tensor_index.insert(t.name.clone(), i);
        }
        let mut kv_index = hashbrown::HashMap::with_capacity_and_hasher(
            kv.len(),
            ahash::RandomState::new(),
        );
        for (i, kvv) in kv.iter().enumerate() {
            kv_index.insert(kvv.key.clone(), i);
        }

        Ok(Gguf {
            map,
            version,
            alignment,
            data_offset,
            n_kv,
            kv,
            n_tensors,
            tensors,
            tensor_index,
            kv_index,
        })
    }

    pub fn find_kv(&self, key: &str) -> Option<&GgufKv> {
        self.kv_index.get(key).map(|&i| &self.kv[i])
    }

    fn warn_type(key: &str, got: u32, expected: &str) {
        crate::log_warn!(
            "GGUF key '{}' has type {}, expected {}; using fallback",
            key,
            got,
            expected
        );
    }

    pub fn get_str(&self, key: &str, fallback: &str) -> String {
        match self.find_kv(key) {
            None => fallback.to_string(),
            Some(kv) => match &kv.value {
                GgufValue::Str(s) => String::from_utf8_lossy(s).into_owned(),
                other => {
                    Self::warn_type(key, other.type_code(), "STRING(8)");
                    fallback.to_string()
                }
            },
        }
    }

    pub fn get_u32(&self, key: &str, fallback: u32) -> u32 {
        match self.find_kv(key) {
            None => fallback,
            Some(kv) => match &kv.value {
                GgufValue::U8(v) => *v as u32,
                GgufValue::I8(v) => (*v).max(0) as u32,
                GgufValue::U16(v) => *v as u32,
                GgufValue::I16(v) => (*v).max(0) as u32,
                GgufValue::U32(v) => *v,
                GgufValue::I32(v) => (*v).max(0) as u32,
                GgufValue::U64(v) => *v as u32,
                GgufValue::I64(v) => (*v).max(0) as u32,
                other => {
                    Self::warn_type(key, other.type_code(), "U8/U16/U32/U64");
                    fallback
                }
            },
        }
    }

    pub fn get_u64(&self, key: &str, fallback: u64) -> u64 {
        match self.find_kv(key) {
            None => fallback,
            Some(kv) => match &kv.value {
                GgufValue::U8(v) => *v as u64,
                GgufValue::I8(v) => (*v).max(0) as u64,
                GgufValue::U16(v) => *v as u64,
                GgufValue::I16(v) => (*v).max(0) as u64,
                GgufValue::U32(v) => *v as u64,
                GgufValue::I32(v) => (*v).max(0) as u64,
                GgufValue::U64(v) => *v,
                GgufValue::I64(v) => (*v).max(0) as u64,
                other => {
                    Self::warn_type(key, other.type_code(), "U8/U16/U32/U64");
                    fallback
                }
            },
        }
    }

    pub fn get_f32(&self, key: &str, fallback: f32) -> f32 {
        match self.find_kv(key) {
            None => fallback,
            Some(kv) => match &kv.value {
                GgufValue::F32(v) => *v,
                GgufValue::F64(v) => *v as f32,
                other => {
                    Self::warn_type(key, other.type_code(), "F32(6)/F64(12)");
                    fallback
                }
            },
        }
    }

    pub fn get_bool(&self, key: &str, fallback: bool) -> bool {
        match self.find_kv(key) {
            None => fallback,
            Some(kv) => match &kv.value {
                GgufValue::Bool(v) => *v,
                other => {
                    Self::warn_type(key, other.type_code(), "BOOL(7)");
                    fallback
                }
            },
        }
    }

    pub fn get_array(&self, key: &str) -> Option<&GgufValue> {
        match self.find_kv(key) {
            None => None,
            Some(kv) => match &kv.value {
                GgufValue::Arr { .. } => Some(&kv.value),
                other => {
                    Self::warn_type(key, other.type_code(), "ARRAY(9)");
                    None
                }
            },
        }
    }

    pub fn find_tensor(&self, name: &str) -> Option<usize> {
        self.tensor_index.get(name).copied()
    }
}
