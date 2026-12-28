use nexus::core::dtype::DType;
use nexus::core::quant::{dequantize_row, f16_to_f32, f32_to_f16};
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

fn quantize_q4k_row(x: &[f32], out: &mut [u8]) {
    assert_eq!(x.len() % 256, 0);
    assert_eq!(out.len(), x.len() / 256 * 144);
    for (bi, blk) in x.chunks_exact(256).enumerate() {
        let ob = &mut out[bi * 144..(bi + 1) * 144];
        let mut mins = [0f32; 8];
        let mut maxs = [0f32; 8];
        for j in 0..8 {
            let sub = &blk[j * 32..(j + 1) * 32];
            mins[j] = sub.iter().copied().fold(f32::INFINITY, f32::min);
            maxs[j] = sub.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        }
        let scales: [f32; 8] = core::array::from_fn(|j| (maxs[j] - mins[j]) / 15.0);
        let dmax = scales.iter().copied().fold(0f32, f32::max);
        let d = if dmax > 0.0 { dmax / 63.0 } else { 1.0 };
        let aux = mins.iter().copied().fold(f32::INFINITY, f32::min);
        let mxmn = mins.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let dmin = if aux != 0.0 {
            -aux / 63.0
        } else if mxmn > 0.0 {
            -mxmn / 63.0
        } else {
            1.0
        };
        let d_eff = f16_to_f32(f32_to_f16(d));
        let dmin_eff = f16_to_f32(f32_to_f16(dmin));
        let mut sc = [0u8; 8];
        let mut mm = [0u8; 8];
        for j in 0..8 {
            let mut s = (scales[j] / d).round() as i32;
            if scales[j] > 0.0 && s == 0 {
                s = 1;
            }
            sc[j] = s.clamp(0, 63) as u8;
            mm[j] = ((-mins[j]) / dmin).round().clamp(0.0, 63.0) as u8;
        }
        ob[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        ob[2..4].copy_from_slice(&f32_to_f16(dmin).to_le_bytes());
        for j in 0..4 {
            ob[4 + j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
            ob[8 + j] = (mm[j] & 63) | ((mm[j + 4] >> 4) << 6);
            ob[12 + j] = (sc[j + 4] & 0x0F) | ((mm[j + 4] & 0x0F) << 4);
        }
        let qs = &mut ob[16..];
        for v in qs.iter_mut() {
            *v = 0;
        }
        for j in 0..8 {
            let dl = d_eff * sc[j] as f32;
            let ml = dmin_eff * mm[j] as f32;
            let qoff = 32 * (j / 2);
            for i in 0..32 {
                let qv: u8 = if dl > 0.0 {
                    ((blk[j * 32 + i] + ml) / dl).round().clamp(0.0, 15.0) as u8
                } else {
                    0
                };
                if j % 2 == 0 {
                    qs[qoff + i] |= qv & 0x0F;
                } else {
                    qs[qoff + i] |= (qv & 0x0F) << 4;
                }
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: quant_q4km <input.gguf> <output.gguf>");
        std::process::exit(2);
    }
    let input = &args[1];
    let output = &args[2];
    let t_start = std::time::Instant::now();

    let g = Gguf::open(input).expect("open input gguf");
    let align = g.alignment as usize;
    let n_tensors = g.tensors.len();
    assert!(align > 0 && align.is_multiple_of(8));

    let mut out_type: Vec<u32> = Vec::with_capacity(n_tensors);
    let mut out_bytes: Vec<u64> = Vec::with_capacity(n_tensors);
    let mut n_q4k = 0usize;
    let mut n_copy = 0usize;
    for t in g.tensors.iter() {
        let dt = DType::from_u32(t.type_).expect("dtype");
        let cols = t.dims[0] as usize;
        let convert = t.ndims == 2 && dt == DType::Q4_0 && cols % 256 == 0;
        if convert {
            out_type.push(DType::Q4K as u32);
            out_bytes.push((t.n_elements / 256) * 144);
            n_q4k += 1;
        } else {
            out_type.push(t.type_);
            out_bytes.push(t.n_bytes);
            n_copy += 1;
        }
    }

    let mut offsets: Vec<u64> = Vec::with_capacity(n_tensors);
    let mut cur: u64 = 0;
    for &b in &out_bytes {
        offsets.push(cur);
        cur += b;
        cur += (align as u64 - (cur % align as u64)) % align as u64;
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
            push_u64(&mut hdr, t.dims[d]);
        }
        push_u32(&mut hdr, out_type[i]);
        push_u64(&mut hdr, offsets[i]);
    }
    while hdr.len() % align != 0 {
        hdr.push(0);
    }

    let file = std::fs::File::create(output).expect("create output");
    let mut w = BufWriter::with_capacity(1 << 20, file);
    w.write_all(&hdr).expect("write header");

    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    for (i, t) in g.tensors.iter().enumerate() {
        let cols = t.dims[0] as usize;
        if out_type[i] == DType::Q4K as u32 {
            let rows = (t.n_elements as usize) / cols;
            let src_row_bytes = (cols / 32) * 18;
            let dst_row_bytes = (cols / 256) * 144;
            let mut buf = vec![0u8; rows * dst_row_bytes];
            let src_base = t.data as usize;
            let chunk_rows = rows.div_ceil(nthreads).max(1);
            std::thread::scope(|scope| {
                for (ci, out_chunk) in buf.chunks_mut(chunk_rows * dst_row_bytes).enumerate() {
                    let r0 = ci * chunk_rows;
                    let r1 = ((ci + 1) * chunk_rows).min(rows);
                    scope.spawn(move || {
                        let mut x = vec![0f32; cols];
                        for r in r0..r1 {
                            let src = unsafe {
                                (src_base as *const u8).add(r * src_row_bytes)
                            };
                            unsafe {
                                dequantize_row(DType::Q4_0, src, x.as_mut_ptr(), cols);
                            }
                            let lo = (r - r0) * dst_row_bytes;
                            quantize_q4k_row(&x, &mut out_chunk[lo..lo + dst_row_bytes]);
                        }
                    });
                }
            });
            w.write_all(&buf).expect("write tensor");
        } else {
            let raw =
                unsafe { std::slice::from_raw_parts(t.data, t.n_bytes as usize) };
            w.write_all(raw).expect("write tensor");
        }
        let written = out_bytes[i] as usize;
        let pad = (align - (written % align)) % align;
        if pad != 0 {
            w.write_all(&vec![0u8; pad]).expect("write pad");
        }
        if (i + 1) % 50 == 0 || i + 1 == n_tensors {
            eprintln!(
                "[quant_q4km] {}/{} tensors ({:.1}s)",
                i + 1,
                n_tensors,
                t_start.elapsed().as_secs_f32()
            );
        }
    }
    w.flush().expect("flush");
    eprintln!(
        "[quant_q4km] done: {} Q4_K + {} copied -> {} ({:.2} GiB) in {:.1}s",
        n_q4k,
        n_copy,
        output,
        cur as f64 / (1024.0 * 1024.0 * 1024.0),
        t_start.elapsed().as_secs_f32()
    );
}
