use nexus::core::dtype::DType;
use nexus::core::quant::{dequantize_row, f32_to_f16};
use nexus::gguf::gguf::{Gguf, GgufValue};
use std::io::{BufWriter, Write};

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_str(buf: &mut Vec<u8>, s: &[u8]) {
    push_u64(buf, s.len() as u64);
    buf.extend_from_slice(s);
}

fn push_value(buf: &mut Vec<u8>, v: &GgufValue) {
    match v {
        GgufValue::U8(x) => buf.push(*x),
        GgufValue::I8(x) => buf.push(*x as u8),
        GgufValue::U16(x) => buf.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I16(x) => buf.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U32(x) => push_u32(buf, *x),
        GgufValue::I32(x) => push_u32(buf, *x as u32),
        GgufValue::F32(x) => push_u32(buf, x.to_bits()),
        GgufValue::Bool(x) => buf.push(if *x { 1 } else { 0 }),
        GgufValue::Str(s) => push_str(buf, s),
        GgufValue::U64(x) => push_u64(buf, *x),
        GgufValue::I64(x) => push_u64(buf, *x as u64),
        GgufValue::F64(x) => push_u64(buf, x.to_bits()),
        GgufValue::Arr { elem_type, items } => {
            push_u32(buf, *elem_type);
            push_u64(buf, items.len() as u64);
            for it in items {
                push_value(buf, it);
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: dequant <input.gguf> <output.gguf>");
        std::process::exit(2);
    }
    let input = &args[1];
    let output = &args[2];

    let g = Gguf::open(input).expect("open input gguf");
    let align = g.alignment as usize;
    let n_tensors = g.tensors.len();

    let ffn = g.get_u32("nexus.feed_forward_length", 0) as i64;
    let moe_ffn = g.get_u32("nexus.expert_feed_forward_length", 0) as i64;

    let mut out_cols: Vec<u64> = Vec::with_capacity(n_tensors);
    for t in g.tensors.iter() {
        let mut oc = t.dims[0];
        if t.ndims == 2 && t.name.ends_with("down_proj.weight") {
            let native = if t.name.contains(".experts.") { moe_ffn } else { ffn };
            if native > 0 && (t.dims[0] as i64) > native {
                oc = native as u64;
            }
        }
        out_cols.push(oc);
    }

    let mut offsets: Vec<u64> = Vec::with_capacity(n_tensors);
    let mut cur: u64 = 0;
    for (i, t) in g.tensors.iter().enumerate() {
        offsets.push(cur);
        let rows = if t.dims[0] != 0 { t.n_elements / t.dims[0] } else { 0 };
        cur += rows * out_cols[i] * 2;
        let pad = (align as u64 - (cur % align as u64)) % align as u64;
        cur += pad;
    }

    let mut hdr: Vec<u8> = Vec::new();
    push_u32(&mut hdr, nexus::error::NX_GGUF_MAGIC);
    push_u32(&mut hdr, 3);
    push_u64(&mut hdr, g.n_tensors);
    push_u64(&mut hdr, g.n_kv);
    for kv in g.kv.iter() {
        push_str(&mut hdr, kv.key.as_bytes());
        push_u32(&mut hdr, kv.value.type_code());
        push_value(&mut hdr, &kv.value);
    }
    for (i, t) in g.tensors.iter().enumerate() {
        push_str(&mut hdr, t.name.as_bytes());
        push_u32(&mut hdr, t.ndims);
        for d in 0..t.ndims as usize {
            let dim = if d == 0 { out_cols[i] } else { t.dims[d] };
            push_u64(&mut hdr, dim);
        }
        push_u32(&mut hdr, 1);
        push_u64(&mut hdr, offsets[i]);
    }
    while hdr.len() % align != 0 {
        hdr.push(0);
    }

    let file = std::fs::File::create(output).expect("create output");
    let mut w = BufWriter::with_capacity(1 << 20, file);
    w.write_all(&hdr).expect("write header");

    let mut f32buf: Vec<f32> = Vec::new();
    let mut f16buf: Vec<u8> = Vec::new();
    for (i, t) in g.tensors.iter().enumerate() {
        let dt = DType::from_u32(t.type_).expect("dtype");
        let cols = t.dims[0] as usize;
        let rows = if cols != 0 { (t.n_elements as usize) / cols } else { 0 };
        let oc = out_cols[i] as usize;
        let block = dt.type_block();
        let bsize = dt.type_size();
        let row_bytes = (cols / block as usize) * bsize;

        f32buf.clear();
        f32buf.resize(cols, 0.0f32);
        f16buf.clear();
        f16buf.reserve(rows * oc * 2);
        for r in 0..rows {
            let src = unsafe { (t.data as *const u8).add(r * row_bytes) };
            unsafe {
                dequantize_row(dt, src, f32buf.as_mut_ptr(), cols);
            }
            for &x in f32buf[..oc].iter() {
                f16buf.extend_from_slice(&f32_to_f16(x).to_le_bytes());
            }
        }
        w.write_all(&f16buf).expect("write tensor");
        let pad = (align - (f16buf.len() % align)) % align;
        if pad != 0 {
            let zeros = [0u8; 64];
            let mut left = pad;
            while left > 0 {
                let n = left.min(zeros.len());
                w.write_all(&zeros[..n]).expect("write pad");
                left -= n;
            }
        }
        if (i + 1) % 50 == 0 || i + 1 == n_tensors {
            eprintln!("[dequant] {}/{} tensors", i + 1, n_tensors);
        }
    }
    w.flush().expect("flush");
    eprintln!(
        "[dequant] done: {} tensors -> {} (F16, {:.2} GiB)",
        n_tensors,
        output,
        cur as f64 / (1024.0 * 1024.0 * 1024.0)
    );
}