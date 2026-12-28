use nexus::core::dtype::DType;
use nexus::core::quant::{dequantize_row, f32_to_f16};
use nexus::gguf::gguf::Gguf;
use std::io::{BufWriter, Write};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: dequant_st <input.gguf> <output.safetensors>");
        std::process::exit(2);
    }
    let input = &args[1];
    let output = &args[2];

    let g = Gguf::open(input).expect("open input gguf");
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

    let mut header = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
    let mut offset: u64 = 0;
    for (i, t) in g.tensors.iter().enumerate() {
        let cols = t.dims[0] as usize;
        let rows = if cols != 0 { (t.n_elements as usize) / cols } else { 0 };
        let nbytes = rows * out_cols[i] as usize * 2;

        let mut shape: Vec<u64> = Vec::with_capacity(t.ndims as usize);
        for d in (0..t.ndims as usize).rev() {
            shape.push(if d == 0 { out_cols[i] } else { t.dims[d] });
        }
        let shape_str: Vec<String> = shape.iter().map(|v| v.to_string()).collect();

        let start = offset;
        let end = offset + nbytes as u64;
        header.push_str(&format!(
            ",\"{}\":{{\"dtype\":\"F16\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            t.name,
            shape_str.join(","),
            start,
            end
        ));
        offset = end;
    }
    header.push('}');

    let header_bytes = header.as_bytes();
    let pad = (8 - ((8 + header_bytes.len()) % 8)) % 8;
    let mut hdr: Vec<u8> = Vec::with_capacity(8 + header_bytes.len() + pad);
    hdr.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    hdr.extend_from_slice(header_bytes);
    hdr.extend(std::iter::repeat(b' ').take(pad));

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
        if (i + 1) % 100 == 0 || i + 1 == n_tensors {
            eprintln!("[dequant_st] {}/{} tensors", i + 1, n_tensors);
        }
    }
    w.flush().expect("flush");
    eprintln!(
        "[dequant_st] done: {} tensors -> {} (F16, {:.2} GiB)",
        n_tensors,
        output,
        offset as f64 / (1024.0 * 1024.0 * 1024.0)
    );
}