#![allow(clippy::approx_constant)]

use nexus::core::dtype::DType;
use nexus::core::kernels;
use nexus::core::ops;
use nexus::core::quant;
use nexus::core::simd;
use nexus::core::tensor::{tensor_numel, Tensor};
use nexus::error::NX_MAX_DIMS;
use nexus::model::lookahead::Ngram;
use nexus::model::sampler::{sample, sampler_defaults};
use nexus::platform::arena::Arena;
use nexus::{api::json, error::NX_ERR_INVAL};

fn nearf(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn test_f16() {
    let vals = [
        0.0f32,
        1.0,
        -1.0,
        0.5,
        65504.0,
        0.00006103515625,
        3.14159265,
        -0.333,
        123.456,
        1e-7,
    ];
    for &v in vals.iter() {
        let h = quant::f32_to_f16(v);
        let back = quant::f16_to_f32(h);
        assert!(
            nearf(back, v, (1e-3 * v.abs()).max(1e-7)),
            "f16 roundtrip {}",
            v
        );
    }
    assert_eq!(quant::f16_to_f32(quant::f32_to_f16(1.0)), 1.0);
    assert_eq!(quant::f16_to_f32(quant::f32_to_f16(-2.0)), -2.0);
}

#[test]
fn test_bf16() {
    let vals = [0.0f32, 1.0, -1.0, 0.1, 12345.0, -0.0001];
    for &v in vals.iter() {
        let back = quant::bf16_to_f32(quant::f32_to_bf16(v));
        assert!(
            nearf(back, v, (v.abs() * 0.01).max(1e-6)),
            "bf16 roundtrip {}",
            v
        );
    }
}

#[test]
fn test_arena() {
    let mut a = Arena::new(256).unwrap();
    let p1 = a.alloc(10, 8);
    let p2 = a.alloc(100, 64);
    assert!(!p1.is_null() && !p2.is_null(), "arena alloc");
    assert_eq!((p2 as usize) % 64, 0, "arena alignment");
    assert!(a.alloc(1000, 8).is_null(), "arena exhaustion");
    a.reset();
    assert!(!a.alloc(200, 8).is_null(), "arena reset");
}

#[test]
fn test_q4_0() {
    let mut block = [0u8; 18];
    let d = quant::f32_to_f16(0.5);
    block[..2].copy_from_slice(&d.to_le_bytes());
    for i in 0..16 {
        block[2 + i] = ((i & 0x0F) | (((15 - i) & 0x0F) << 4)) as u8;
    }
    let mut out = [0.0f32; 32];
    unsafe { quant::dequantize_row(DType::Q4_0, block.as_ptr(), out.as_mut_ptr(), 32) };
    for i in 0..16 {
        assert!(nearf(out[i], 0.5 * ((i & 0x0F) as i32 - 8) as f32, 1e-5));
        assert!(nearf(out[i + 16], 0.5 * ((15 - i) as i32 - 8) as f32, 1e-5));
    }
}

#[test]
fn test_q8_0() {
    let mut block = [0u8; 34];
    let d = quant::f32_to_f16(0.25);
    block[..2].copy_from_slice(&d.to_le_bytes());
    for i in 0..32 {
        block[2 + i] = ((i as i32 - 16) as i8) as u8;
    }
    let mut out = [0.0f32; 32];
    unsafe { quant::dequantize_row(DType::Q8_0, block.as_ptr(), out.as_mut_ptr(), 32) };
    for i in 0..32 {
        assert!(nearf(out[i], 0.25 * (i as i32 - 16) as f32, 1e-5));
    }
}

fn f32_tensor(data: *const u8, dims: [u64; 2], n_elements: u64) -> Tensor {
    let mut t = Tensor::empty();
    t.type_ = DType::F32;
    t.ndims = 2;
    t.dims[0] = dims[0];
    t.dims[1] = dims[1];
    t.dims[2..].fill(0);
    t.data = data;
    t.n_elements = n_elements;
    t
}

#[test]
fn test_matmul() {
    let w = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x = [1.0f32, 0.0, 0.0, 1.0, 2.0, 1.0];
    let mut y = [0.0f32; 6];
    let t = f32_tensor(w.as_ptr() as *const u8, [3, 2], 6);
    unsafe { ops::matmul(&t, x.as_ptr(), 2, y.as_mut_ptr(), &None) };
    assert!(nearf(y[0], 1.0, 1e-6));
    assert!(nearf(y[1], 4.0, 1e-6));
    assert!(nearf(y[2], 8.0, 1e-6));
    assert!(nearf(y[3], 20.0, 1e-6));
    let d = unsafe { ops::vec_dot(w.as_ptr(), x.as_ptr(), 3) };
    assert!(nearf(d, 1.0, 1e-6));
}

#[test]
fn test_softmax() {
    let mut v = [1.0f32, 2.0, 3.0, 4.0];
    unsafe { ops::softmax_inplace(v.as_mut_ptr(), 4) };
    let sum: f32 = v.iter().sum();
    assert!(nearf(sum, 1.0, 1e-5));
    assert!(v[3] > v[2] && v[2] > v[1] && v[1] > v[0]);
}

#[test]
fn test_rmsnorm() {
    let x = [1.0f32, 2.0, 3.0, 4.0];
    let w = [1.0f32; 4];
    let mut out = [0.0f32; 4];
    unsafe { ops::rmsnorm(out.as_mut_ptr(), x.as_ptr(), w.as_ptr(), 4, 0.0) };
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / 4.0).sqrt();
    for i in 0..4 {
        assert!(nearf(out[i], x[i] / rms, 1e-5));
    }
}

#[test]
fn test_json() {
    let text = b"{\"messages\":[{\"role\":\"user\",\"content\":\"xin ch\xC3\xA0o \\\"b\\\"\"}],\"temperature\":0.5,\"stream\":true,\"n\":3}";
    let v = json::parse(text).expect("json parse");
    assert_eq!(v.type_name(), "object");
    let msgs = v.get("messages").unwrap().as_array().unwrap();
    assert_eq!(msgs.len(), 1);
    assert!(nearf(v.get_number("temperature", -1.0) as f32, 0.5, 1e-6));
    assert!(v.get_bool("stream", false));
    assert_eq!(v.get_int("n", -1), 3);
    let m = &msgs[0];
    assert_eq!(m.get_string("role", ""), "user");
    assert_eq!(m.get_string("content", ""), "xin ch\u{00e0}o \"b\"");
}

#[test]
fn test_sampler() {
    let logits = [0.0f32, 0.0, 10.0, 0.0, 0.0];
    let mut rng = 42u64;
    let mut p = sampler_defaults();
    p.temperature = 0.0;
    let tok = sample(&logits, &p, &[], &mut rng);
    assert_eq!(tok, 2, "greedy sampler");
    p.temperature = 1.0;
    p.top_k = 2;
    p.top_p = 0.0;
    p.min_p = 0.0;
    rng = 12345;
    let tok = sample(&logits, &p, &[], &mut rng);
    assert!(tok >= 0 && tok < 5);
}

#[test]
fn test_rope() {
    let mut v = [1.0f32, 0.0, 0.0, 0.0];
    unsafe { ops::rope(v.as_mut_ptr(), 4, 0, 10000.0) };
    assert!(nearf(v[0], 1.0, 1e-6) && nearf(v[1], 0.0, 1e-6));
    unsafe { ops::rope(v.as_mut_ptr(), 4, 1, 10000.0) };
    assert!(v[0].abs() <= 1.0);
}

#[test]
fn test_f16_kernels() {
    const N: usize = 37;
    let mut src = [0u16; N];
    let mut x = [0.0f32; N];
    let mut y = [0.0f32; N];
    let mut refv = [0.0f32; N];
    for i in 0..N {
        src[i] = quant::f32_to_f16(0.25 * (i as f32 - 18.0) + 0.125);
        x[i] = 0.03125 * (i as f32 + 1.0) - 0.5;
        y[i] = 0.5 * i as f32;
    }
    let mut r = 0.0f32;
    for i in 0..N {
        r += quant::f16_to_f32(src[i]) * x[i];
    }
    let d = unsafe { kernels::dot_f16(src.as_ptr(), x.as_ptr(), N) };
    assert!(nearf(d, r, 1e-3 * 1.0f32.max(r.abs())));
    unsafe { kernels::axpy_f16(y.as_mut_ptr(), src.as_ptr(), 1.5, N) };
    for i in 0..N {
        refv[i] = 0.5 * i as f32 + 1.5 * quant::f16_to_f32(src[i]);
        assert!(nearf(y[i], refv[i], 1e-3 * 1.0f32.max(refv[i].abs())));
    }
    unsafe { kernels::convert_f16(src.as_ptr(), refv.as_mut_ptr(), N) };
    for i in 0..N {
        assert!(nearf(refv[i], quant::f16_to_f32(src[i]), 1e-6));
    }
}

#[test]
fn test_ngram() {
    let ids = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3];
    let mut out = [0i32; 8];
    let mut g = Ngram::create(2, 3, 1000).unwrap();
    g.observe(&ids, 0);
    let n = g.propose(&ids, 4, &mut out);
    assert!(n > 0, "ngram proposes a continuation");
    assert!(
        n >= 1 && out[0] == 4,
        "ngram picks the longest continuation"
    );
}

#[test]
fn test_matmul_batch() {
    let w0 = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let w1 = [-1.0f32, 0.5, 2.0, -3.0, 1.5, 0.25];
    let x = [1.0f32, -2.0, 0.5];
    let mut y0 = [0.0f32; 2];
    let mut y1 = [0.0f32; 2];
    let t0 = f32_tensor(w0.as_ptr() as *const u8, [3, 2], 6);
    let t1 = f32_tensor(w1.as_ptr() as *const u8, [3, 2], 6);
    unsafe { ops::matmul(&t0, x.as_ptr(), 1, y0.as_mut_ptr(), &None) };
    unsafe { ops::matmul(&t1, x.as_ptr(), 1, y1.as_mut_ptr(), &None) };
    let jobs = [
        ops::MatmulJob {
            w: t0,
            x: x.as_ptr(),
            n_tokens: 1,
            y: y0.as_mut_ptr() as *mut f32,
            bias: std::ptr::null(),
        },
        ops::MatmulJob {
            w: t1,
            x: x.as_ptr(),
            n_tokens: 1,
            y: y1.as_mut_ptr() as *mut f32,
            bias: std::ptr::null(),
        },
    ];
    let mut b0 = [0.0f32; 2];
    let mut b1 = [0.0f32; 2];
    let jobs2 = [
        ops::MatmulJob {
            w: t0,
            x: x.as_ptr(),
            n_tokens: 1,
            y: b0.as_mut_ptr(),
            bias: std::ptr::null(),
        },
        ops::MatmulJob {
            w: t1,
            x: x.as_ptr(),
            n_tokens: 1,
            y: b1.as_mut_ptr(),
            bias: std::ptr::null(),
        },
    ];
    let _ = jobs;
    unsafe { ops::matmul_batch(&jobs2, &None) };
    for i in 0..2 {
        assert!(nearf(b0[i], y0[i], 1e-5));
        assert!(nearf(b1[i], y1[i], 1e-5));
    }
}

fn hex_nibble(c: u8) -> i32 {
    match c {
        b'0'..=b'9' => (c - b'0') as i32,
        b'a'..=b'f' => (c - b'a' + 10) as i32,
        b'A'..=b'F' => (c - b'A' + 10) as i32,
        _ => -1,
    }
}

#[test]
fn test_quant_fixture() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tests/fixtures/quant_synthetic.txt"
    );
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(_) => {
            eprintln!("quant fixture not found, skipping");
            return;
        }
    };
    let mut lines = content.lines();
    while let Some(header) = lines.next() {
        if !header.starts_with("TYPE ") {
            continue;
        }
        let parts: Vec<&str> = header.split_whitespace().collect();
        let tname = parts[1];
        let n: usize = parts[3].parse().unwrap();
        let hexline = lines.next().unwrap();
        let hex = hexline.strip_prefix("HEX ").unwrap();
        let mut raw = vec![0u8; hex.len() / 2];
        for i in 0..raw.len() {
            let hi = hex_nibble(hex.as_bytes()[2 * i]);
            let lo = hex_nibble(hex.as_bytes()[2 * i + 1]);
            raw[i] = ((hi << 4) | lo) as u8;
        }
        let floatline = lines.next().unwrap();
        let floats: Vec<f32> = floatline
            .strip_prefix("FLOAT ")
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        assert_eq!(floats.len(), n);
        let ty = match tname {
            "Q3_K" => DType::Q3K,
            "Q4_K" => DType::Q4K,
            "Q5_K" => DType::Q5K,
            "BF16" => DType::BF16,
            "Q4_0" => DType::Q4_0,
            "Q8_0" => DType::Q8_0,
            "Q5_0" => DType::Q5_0,
            other => panic!("unknown fixture type {}", other),
        };
        let mut got = vec![0.0f32; n];
        unsafe { quant::dequantize_row(ty, raw.as_ptr(), got.as_mut_ptr(), n) };

        let ones = vec![1.0f32; n];
        let mut fused = 0.0f32;
        unsafe { quant::row_dot_multi(ty, raw.as_ptr(), ones.as_ptr(), 1, n, &mut fused, 1) };
        let ref_dot: f32 = got.iter().sum();
        assert!(
            (ref_dot - fused).abs() <= 1e-4 * 1.0f32.max(ref_dot.abs()),
            "{} fused dot mismatch",
            tname
        );

        let xv: Vec<f32> = (0..n).map(|z| (z as f32 * 0.137).sin() - 0.2).collect();
        let want: f32 = got.iter().zip(xv.iter()).map(|(a, b)| a * b).sum();
        let mut have = 0.0f32;
        unsafe { quant::row_dot_multi(ty, raw.as_ptr(), xv.as_ptr(), 1, n, &mut have, 1) };
        assert!(
            (want - have).abs() <= 1e-4 * 1.0f32.max(want.abs()),
            "{} random x",
            tname
        );

        for i in 0..n {
            let tol = 1e-5 * 1.0f32.max(floats[i].abs());
            assert!(
                (got[i] - floats[i]).abs() <= tol,
                "{} value {} got {} expected {}",
                tname,
                i,
                got[i],
                floats[i]
            );
        }
    }
}

#[test]
fn test_quant_multi_token() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tests/fixtures/quant_synthetic.txt"
    );
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(_) => {
            eprintln!("quant fixture not found, skipping");
            return;
        }
    };
    let mut lines = content.lines();
    while let Some(header) = lines.next() {
        if !header.starts_with("TYPE ") {
            continue;
        }
        let parts: Vec<&str> = header.split_whitespace().collect();
        let tname = parts[1];
        let n: usize = parts[3].parse().unwrap();
        let hexline = lines.next().unwrap();
        let hex = hexline.strip_prefix("HEX ").unwrap();
        let mut raw = vec![0u8; hex.len() / 2];
        for i in 0..raw.len() {
            let hi = hex_nibble(hex.as_bytes()[2 * i]);
            let lo = hex_nibble(hex.as_bytes()[2 * i + 1]);
            raw[i] = ((hi << 4) | lo) as u8;
        }
        let floatsline = lines.next().unwrap();
        let floats: Vec<f32> = floatsline
            .strip_prefix("FLOAT ")
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        assert_eq!(floats.len(), n);
        let ty = match tname {
            "Q3_K" => DType::Q3K,
            "Q4_K" => DType::Q4K,
            "Q5_K" => DType::Q5K,
            "BF16" => DType::BF16,
            "Q4_0" => DType::Q4_0,
            "Q8_0" => DType::Q8_0,
            "Q5_0" => DType::Q5_0,
            other => panic!("unknown fixture type {}", other),
        };

        let mut ref_deq = vec![0.0f32; n];
        unsafe { quant::dequantize_row(ty, raw.as_ptr(), ref_deq.as_mut_ptr(), n) };

        let nt = 4usize;
        let mut x = vec![0.0f32; nt * n];
        for t in 0..nt {
            for i in 0..n {
                x[t * n + i] = ((t * 7 + i) as f32 * 0.0731).sin() - 0.3;
            }
        }

        let mut multi = vec![0.0f32; nt];
        unsafe {
            quant::row_dot_multi(ty, raw.as_ptr(), x.as_ptr(), nt, n, multi.as_mut_ptr(), 1);
        }

        for t in 0..nt {
            let want: f32 = ref_deq
                .iter()
                .zip(x[t * n..(t + 1) * n].iter())
                .map(|(a, b)| a * b)
                .sum();
            assert!(
                (want - multi[t]).abs() <= 1e-3 * 1.0f32.max(want.abs()),
                "{} multi-token t={} want={} got={}",
                tname,
                t,
                want,
                multi[t]
            );
        }
    }
}

#[test]
fn test_pairs_tile_prefill() {
    if !simd::pairs_kernel_ok(DType::Q4_0) {
        eprintln!("pairs tile kernel unavailable on this host, skipping");
        return;
    }
    let cols = 64usize;
    let rows = 5usize;
    let block = cols / 32;
    let row_bytes = block * 18;
    let mut raw = vec![0u8; row_bytes * rows];
    let mut state = 0x1234_5678u64;
    for b in raw.iter_mut() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        *b = (state >> 33) as u8;
    }
    for r in 0..rows {
        for c in 0..block {
            let p = r * row_bytes + c * 18;
            let d = quant::f32_to_f16(0.25 + 0.05 * (r * block + c) as f32);
            raw[p..p + 2].copy_from_slice(&d.to_le_bytes());
        }
    }
    let mut w = Tensor::empty();
    w.type_ = DType::Q4_0;
    w.ndims = 2;
    w.dims[0] = cols as u64;
    w.dims[1] = rows as u64;
    w.data = raw.as_ptr();
    w.n_elements = (cols * rows) as u64;

    for &nt in [2usize, 3, 5, 17, 27].iter() {
        let mut x = vec![0.0f32; nt * cols];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (((i * 37) % 101) as f32 / 50.5 - 1.0) * 0.75;
        }
        let mut want = vec![0.0f32; nt * rows];
        unsafe {
            for r in 0..rows {
                quant::row_dot_multi(
                    DType::Q4_0,
                    raw.as_ptr().add(r * row_bytes),
                    x.as_ptr(),
                    nt,
                    cols,
                    want.as_mut_ptr().add(r),
                    rows,
                );
            }
        }
        let mut got = vec![0.0f32; nt * rows];
        unsafe { ops::matmul(&w, x.as_ptr(), nt, got.as_mut_ptr(), &None) };
        for t in 0..nt {
            for r in 0..rows {
                let a = want[t * rows + r];
                let b = got[t * rows + r];
                assert!(
                    (a - b).abs() <= 1e-2 * 1.0f32.max(a.abs()),
                    "pairs tile nt={} token={} row={} want={} got={}",
                    nt,
                    t,
                    r,
                    a,
                    b
                );
            }
        }
    }
}
#[test]
fn test_quant_multi_token_i16() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tests/fixtures/quant_synthetic.txt"
    );
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(_) => {
            eprintln!("quant fixture not found, skipping");
            return;
        }
    };
    let mut lines = content.lines();
    while let Some(header) = lines.next() {
        if !header.starts_with("TYPE ") {
            continue;
        }
        let parts: Vec<&str> = header.split_whitespace().collect();
        let tname = parts[1];
        let n: usize = parts[3].parse().unwrap();
        let hexline = lines.next().unwrap();
        let hex = hexline.strip_prefix("HEX ").unwrap();
        let mut raw = vec![0u8; hex.len() / 2];
        for i in 0..raw.len() {
            let hi = hex_nibble(hex.as_bytes()[2 * i]);
            let lo = hex_nibble(hex.as_bytes()[2 * i + 1]);
            raw[i] = ((hi << 4) | lo) as u8;
        }
        let floatsline = lines.next().unwrap();
        let floats: Vec<f32> = floatsline
            .strip_prefix("FLOAT ")
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        assert_eq!(floats.len(), n);
        let ty = match tname {
            "Q4_K" => DType::Q4K,
            "Q5_K" => DType::Q5K,
            "Q4_0" => DType::Q4_0,
            "Q8_0" => DType::Q8_0,
            other => panic!("unknown fixture type {}", other),
        };
        if !matches!(ty, DType::Q4_0 | DType::Q8_0 | DType::Q4K | DType::Q5K) {
            continue;
        }

        let mut ref_deq = vec![0.0f32; n];
        unsafe { quant::dequantize_row(ty, raw.as_ptr(), ref_deq.as_mut_ptr(), n) };

        let nt = 1usize;
        let mut x = vec![0.0f32; nt * n];
        for i in 0..n {
            x[i] = (i as f32 * 0.0731).sin() - 0.3;
        }
        let mut xq = vec![0i16; n];
        let mut sx = [0.0f32; 1];
        unsafe {
            sx[0] = kernels::quantize_i16(x.as_ptr(), xq.as_mut_ptr(), n);
            let mut got = [0.0f32; 1];
            simd::quant_row_dot_multi_i16(
                ty,
                raw.as_ptr(),
                xq.as_ptr(),
                sx.as_ptr(),
                nt,
                n,
                got.as_mut_ptr(),
                1,
                false,
            );
            let want: f32 = ref_deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            assert!(
                (want - got[0]).abs() <= 5e-3 * 1.0f32.max(want.abs()),
                "{} i16 want={} got={}",
                tname,
                want,
                got[0]
            );
        }
    }
}

#[test]
fn test_tensor_numel() {
    let w = [0.0f32; 6];
    let t = f32_tensor(w.as_ptr() as *const u8, [3, 2], 6);
    assert_eq!(tensor_numel(&t), 6);
    let _ = NX_MAX_DIMS;
    let _ = NX_ERR_INVAL;
}

fn scalar_softmax(x: &mut [f32]) {
    let mut maxv = x[0];
    for &v in x.iter() {
        if v > maxv {
            maxv = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - maxv).exp();
        *v = e;
        sum += e;
    }
    if sum > 0.0 {
        for v in x.iter_mut() {
            *v /= sum;
        }
    }
}

fn lcg_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        })
        .collect()
}

#[test]
fn test_softmax_parity() {
    for &n in &[1usize, 2, 7, 8, 9, 31, 64, 129, 512, 4096] {
        let src = lcg_vec(n, n as u64 * 7919 + 13);
        let mut want = src.clone();
        scalar_softmax(&mut want);

        let mut got = src.clone();
        unsafe { nexus::core::simd::softmax(got.as_mut_ptr(), n) };
        for i in 0..n {
            assert!(
                (got[i] - want[i]).abs() <= 2e-6 + 2e-6 * want[i].abs(),
                "softmax avx/wide n={} i={} got={} want={}",
                n,
                i,
                got[i],
                want[i]
            );
        }

        let mut port = src.clone();
        unsafe { nexus::core::simd::softmax_wide(port.as_mut_ptr(), n) };
        for i in 0..n {
            assert!(
                (port[i] - want[i]).abs() <= 2e-6 + 2e-6 * want[i].abs(),
                "softmax wide n={} i={} got={} want={}",
                n,
                i,
                port[i],
                want[i]
            );
        }
        let sum: f32 = got.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "softmax sum {} at n={}", sum, n);
    }
}

#[test]
fn test_swiglu_parity() {
    for &n in &[1usize, 3, 8, 15, 64, 2338, 9352] {
        let gate = lcg_vec(n, n as u64 * 104729 + 7)
            .iter()
            .map(|v| v * 6.0)
            .collect::<Vec<_>>();
        let up = lcg_vec(n, n as u64 * 155921 + 11);
        let want: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| (g / (1.0f32 + (-g).exp())) * u)
            .collect();

        let mut got = gate.clone();
        unsafe { nexus::core::simd::swiglu(got.as_mut_ptr(), up.as_ptr(), n) };
        for i in 0..n {
            let tol = 1e-5 * 1.0f32.max(want[i].abs());
            assert!(
                (got[i] - want[i]).abs() <= tol,
                "swiglu avx n={} i={} {} vs {}",
                n,
                i,
                got[i],
                want[i]
            );
        }

        let mut port = gate.clone();
        unsafe { nexus::core::simd::swiglu_wide(port.as_mut_ptr(), up.as_ptr(), n) };
        for i in 0..n {
            let tol = 1e-5 * 1.0f32.max(want[i].abs());
            assert!(
                (port[i] - want[i]).abs() <= tol,
                "swiglu wide n={} i={} {} vs {}",
                n,
                i,
                port[i],
                want[i]
            );
        }
    }
}

#[test]
fn test_silu_parity() {
    let n = 1000usize;
    let src = lcg_vec(n, 424242)
        .iter()
        .map(|v| v * 9.0)
        .collect::<Vec<_>>();
    let want: Vec<f32> = src.iter().map(|&v| v / (1.0f32 + (-v).exp())).collect();
    let mut got = src.clone();
    unsafe { nexus::core::simd::silu(got.as_mut_ptr(), n) };
    for i in 0..n {
        let tol = 1e-5 * 1.0f32.max(want[i].abs());
        assert!(
            (got[i] - want[i]).abs() <= tol,
            "silu i={} {} vs {}",
            i,
            got[i],
            want[i]
        );
    }
}

#[test]
fn test_rope_apply_parity() {
    for &head_dim in &[8usize, 64, 128] {
        let half = head_dim / 2;
        let base = lcg_vec(head_dim, 99 + head_dim as u64);
        let cos = lcg_vec(half, 7 + head_dim as u64);
        let sin = lcg_vec(half, 11 + head_dim as u64);

        let mut want = base.clone();
        for i in 0..half {
            let a = base[i];
            let b = base[i + half];
            want[i] = a * cos[i] - b * sin[i];
            want[i + half] = b * cos[i] + a * sin[i];
        }

        for (tag, ptr) in [("avx", 0usize), ("wide", 1usize)] {
            let mut got = base.clone();
            unsafe {
                if ptr == 0 {
                    nexus::core::simd::rope_apply(
                        got.as_mut_ptr(),
                        head_dim,
                        cos.as_ptr(),
                        sin.as_ptr(),
                    )
                } else {
                    nexus::core::simd::rope_apply_wide(
                        got.as_mut_ptr(),
                        head_dim,
                        cos.as_ptr(),
                        sin.as_ptr(),
                    )
                }
            }
            for i in 0..head_dim {
                let tol = 2e-6 * 1.0f32.max(want[i].abs());
                assert!(
                    (got[i] - want[i]).abs() <= tol,
                    "rope {} head_dim={} i={} {} vs {}",
                    tag,
                    head_dim,
                    i,
                    got[i],
                    want[i]
                );
            }
        }
    }
}

#[test]
fn test_f16_bulk_matches_scalar() {
    let n = 777usize;
    let src = lcg_vec(n, 5150)
        .iter()
        .map(|v| v * 100.0)
        .collect::<Vec<_>>();
    let mut want = vec![0u16; n];
    for i in 0..n {
        want[i] = quant::f32_to_f16(src[i]);
    }
    let mut got = vec![0u16; n];
    unsafe { nexus::core::simd::f32_to_f16_bulk(src.as_ptr(), got.as_mut_ptr(), n) };
    assert_eq!(got, want, "f32_to_f16 bulk");
}

#[cfg(feature = "candle")]
#[test]
fn test_candle_matmul_parity() {
    use nexus::core::candle_ops::Candle;

    let w = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x = [1.0f32, 0.0, 0.0, 1.0, 2.0, 1.0];
    let t = f32_tensor(w.as_ptr() as *const u8, [3, 2], 6);
    let mut yref = [0.0f32; 4];
    unsafe { ops::matmul(&t, x.as_ptr(), 2, yref.as_mut_ptr(), &None) };
    let mut yc = [0.0f32; 4];
    let mut c = Candle::new().expect("candle init");
    let ok = unsafe { c.matmul(&t, x.as_ptr(), std::ptr::null(), 2, yc.as_mut_ptr(), false) };
    assert!(ok, "candle f32 matmul supported");
    for i in 0..4 {
        assert!(
            (yref[i] - yc[i]).abs() <= 1e-4,
            "candle f32 y[{}] {} vs {}",
            i,
            yc[i],
            yref[i]
        );
    }

    let (cols, rows) = (32usize, 2usize);
    let mut raw = vec![0u8; rows * 18];
    for r in 0..rows {
        let base = r * 18;
        let d = quant::f32_to_f16(0.5);
        raw[base..base + 2].copy_from_slice(&d.to_le_bytes());
        for i in 0..16 {
            raw[base + 2 + i] = ((i & 0x0F) | (((15 - i) & 0x0F) << 4)) as u8;
        }
    }
    let mut xt = vec![0.0f32; 3 * cols];
    for (i, v) in xt.iter_mut().enumerate() {
        *v = ((i as f32) * 0.01).sin();
    }
    let mut tq = Tensor::empty();
    tq.type_ = DType::Q4_0;
    tq.ndims = 2;
    tq.dims[0] = cols as u64;
    tq.dims[1] = rows as u64;
    tq.dims[2..].fill(0);
    tq.data = raw.as_ptr();
    tq.n_elements = (rows * cols) as u64;

    let mut yr = vec![0.0f32; 3 * rows];
    unsafe { ops::matmul(&tq, xt.as_ptr(), 3, yr.as_mut_ptr(), &None) };
    let mut yc2 = vec![0.0f32; 3 * rows];
    let ok2 = unsafe { c.matmul(&tq, xt.as_ptr(), std::ptr::null(), 3, yc2.as_mut_ptr(), false) };
    assert!(ok2, "candle q4_0 matmul supported");
    for i in 0..3 * rows {
        let tol = 2e-2 * (1.0 + yr[i].abs());
        assert!(
            (yr[i] - yc2[i]).abs() <= tol,
            "candle q4_0 y[{}] {} vs {}",
            i,
            yc2[i],
            yr[i]
        );
    }
}

#[test]
fn test_gemm_f32_prefill_parity() {
    let pool = Some(nexus::platform::Pool::create(4).expect("pool"));

    {
        let (dim, n_tokens, hidden, h) = (64usize, 12usize, 256usize, 1usize);
        let mut w = vec![0.0f32; dim * dim];
        let mut q = vec![0.0f32; n_tokens * hidden];
        for (i, v) in w.iter_mut().enumerate() {
            *v = ((i as f32) * 0.031).sin() * 0.5;
        }
        for (i, v) in q.iter_mut().enumerate() {
            *v = ((i as f32) * 0.017).cos() * 0.5;
        }
        let mut got = vec![0.0f32; n_tokens * hidden];
        unsafe {
            ops::sgemm_f32(
                dim,
                n_tokens,
                dim,
                got.as_mut_ptr().add(h * dim),
                hidden as isize,
                1,
                false,
                w.as_ptr(),
                1,
                dim as isize,
                q.as_ptr().add(h * dim),
                hidden as isize,
                1,
            );
        }
        for t in 0..n_tokens {
            for d in 0..dim {
                let mut want = 0.0f32;
                for k in 0..dim {
                    want += w[d * dim + k] * q[t * hidden + h * dim + k];
                }
                let actual = got[t * hidden + h * dim + d];
                assert!(
                    (actual - want).abs() <= 1e-4 * (1.0 + want.abs()),
                    "sgemm_f32 q_prep t={} d={}: {} vs {}",
                    t,
                    d,
                    actual,
                    want
                );
            }
        }
    }

    {
        let (cols, native_cols, rows, n_tokens) = (128usize, 100usize, 65usize, 36usize);
        let row_bytes = (cols / 32) * 18;
        let mut raw = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            for b in 0..(cols / 32) {
                let off = r * row_bytes + b * 18;
                let d = quant::f32_to_f16(0.05 * (1.0 + ((r + b) % 7) as f32));
                raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                for i in 0..16 {
                    raw[off + 2 + i] = ((((r + b + i) * 3) & 0x0F)
                        | ((((r + b + i) * 5 + 1) & 0x0F) << 4)) as u8;
                }
            }
        }
        let mut tq = Tensor::empty();
        tq.type_ = DType::Q4_0;
        tq.ndims = 2;
        tq.dims[0] = cols as u64;
        tq.dims[1] = rows as u64;
        tq.data = raw.as_ptr();
        tq.n_elements = (rows * cols) as u64;

        let mut x = vec![0.0f32; n_tokens * native_cols];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.013).sin();
        }
        let mut bias = vec![0.0f32; rows];
        for (r, v) in bias.iter_mut().enumerate() {
            *v = 0.01 * r as f32;
        }
        let mut deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            unsafe {
                quant::dequantize_row(
                    DType::Q4_0,
                    raw.as_ptr().add(r * row_bytes),
                    deq.as_mut_ptr().add(r * cols),
                    cols,
                );
            }
        }
        let mut want = vec![0.0f32; n_tokens * rows];
        for t in 0..n_tokens {
            for r in 0..rows {
                let mut s = 0.0f64;
                for k in 0..native_cols {
                    s += deq[r * cols + k] as f64 * x[t * native_cols + k] as f64;
                }
                want[t * rows + r] = s as f32;
            }
        }

        let mut got = vec![0.0f32; n_tokens * rows];
        unsafe { ops::matmul_padded(&tq, x.as_ptr(), native_cols, n_tokens, got.as_mut_ptr(), &pool) };
        for i in 0..n_tokens * rows {
            assert!(
                (got[i] - want[i]).abs() <= 1e-3 * (1.0 + want[i].abs()),
                "q4_0 gemm_f32 padded idx={}: {} vs {}",
                i,
                got[i],
                want[i]
            );
        }

        let mut acc = vec![0.5f32; n_tokens * rows];
        unsafe {
            ops::matmul_accumulate_padded(
                &tq,
                x.as_ptr(),
                native_cols,
                n_tokens,
                acc.as_mut_ptr(),
                &pool,
            )
        };
        for i in 0..n_tokens * rows {
            let exp = 0.5 + want[i];
            assert!(
                (acc[i] - exp).abs() <= 1e-3 * (1.0 + exp.abs()),
                "q4_0 gemm_f32 accum idx={}: {} vs {}",
                i,
                acc[i],
                exp
            );
        }

        let mut batch_y = vec![0.0f32; n_tokens * rows];
        let jobs = [ops::MatmulJob {
            w: tq,
            x: x.as_ptr(),
            n_tokens,
            y: batch_y.as_mut_ptr(),
            bias: bias.as_ptr(),
        }];
        unsafe { ops::matmul_batch_padded(&jobs, native_cols, &pool) };
        for t in 0..n_tokens {
            for r in 0..rows {
                let exp = want[t * rows + r] + bias[r];
                let actual = batch_y[t * rows + r];
                assert!(
                    (actual - exp).abs() <= 1e-3 * (1.0 + exp.abs()),
                    "q4_0 gemm_f32 batch t={} r={}: {} vs {}",
                    t,
                    r,
                    actual,
                    exp
                );
            }
        }
    }

    {
        let (cols, rows, n_tokens) = (256usize, 65usize, 66usize);
        let row_bytes = 144usize;
        let mut raw = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            let off = r * row_bytes;
            let d = quant::f32_to_f16(0.02 * (1.0 + (r % 5) as f32));
            let dmin = quant::f32_to_f16(0.01 * (1.0 + (r % 3) as f32));
            raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
            raw[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
            for j in 0..12 {
                raw[off + 4 + j] = ((r * 7 + j * 11) & 0x3F) as u8;
            }
            for j in 0..128 {
                raw[off + 16 + j] = ((r + j * 3) & 0xFF) as u8;
            }
        }
        let mut tq = Tensor::empty();
        tq.type_ = DType::Q4K;
        tq.ndims = 2;
        tq.dims[0] = cols as u64;
        tq.dims[1] = rows as u64;
        tq.data = raw.as_ptr();
        tq.n_elements = (rows * cols) as u64;

        let mut x = vec![0.0f32; n_tokens * cols];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.011).cos();
        }
        let mut bias = vec![0.0f32; rows];
        for (r, v) in bias.iter_mut().enumerate() {
            *v = -0.02 * r as f32;
        }
        let mut deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            unsafe {
                quant::dequantize_row(
                    DType::Q4K,
                    raw.as_ptr().add(r * row_bytes),
                    deq.as_mut_ptr().add(r * cols),
                    cols,
                );
            }
        }
        let mut got = vec![0.0f32; n_tokens * rows];
        unsafe {
            ops::matmul_add_bias(&tq, x.as_ptr(), bias.as_ptr(), n_tokens, got.as_mut_ptr(), &pool)
        };
        let mut got1 = vec![0.0f32; rows];
        for t in 0..n_tokens {
            unsafe {
                ops::matmul_add_bias(
                    &tq,
                    x.as_ptr().add(t * cols),
                    bias.as_ptr(),
                    1,
                    got1.as_mut_ptr(),
                    &None,
                );
            }
            for r in 0..rows {
                let mut s = 0.0f64;
                let mut l1 = 0.0f64;
                for k in 0..cols {
                    let wv = deq[r * cols + k] as f64;
                    let xv = x[t * cols + k] as f64;
                    s += wv * xv;
                    l1 += wv.abs() * xv.abs();
                }
                let exp = s as f32 + bias[r];
                let actual = got[t * rows + r];
                assert!(
                    (actual - exp).abs() <= 1e-2 * (1.0 + l1 as f32),
                    "q4_k prefill f32-acc t={} r={}: {} vs {} (l1={})",
                    t,
                    r,
                    actual,
                    exp,
                    l1
                );
                assert!(
                    (actual - got1[r]).abs() <= 1e-4 * (1.0 + got1[r].abs()),
                    "q4_k prefill vs decode t={} r={}: {} vs {}",
                    t,
                    r,
                    actual,
                    got1[r]
                );
            }
        }
    }

    {
        let (cols, rows, n_tokens) = (128usize, 65usize, 12usize);
        let mut raw_u16 = vec![0u16; rows * cols];
        for (i, v) in raw_u16.iter_mut().enumerate() {
            *v = quant::f32_to_f16(((i as f32) * 0.019).sin() * 0.5);
        }
        let mut t16 = Tensor::empty();
        t16.type_ = DType::F16;
        t16.ndims = 2;
        t16.dims[0] = cols as u64;
        t16.dims[1] = rows as u64;
        t16.data = raw_u16.as_ptr() as *const u8;
        t16.n_elements = (rows * cols) as u64;

        let mut x = vec![0.0f32; n_tokens * cols];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.023).cos();
        }
        let mut bias = vec![0.0f32; rows];
        for (r, v) in bias.iter_mut().enumerate() {
            *v = 0.03 * r as f32;
        }
        let mut got = vec![0.0f32; n_tokens * rows];
        unsafe {
            ops::matmul_add_bias(&t16, x.as_ptr(), bias.as_ptr(), n_tokens, got.as_mut_ptr(), &pool)
        };
        for t in 0..n_tokens {
            for r in 0..rows {
                let mut s = 0.0f64;
                for k in 0..cols {
                    s += quant::f16_to_f32(raw_u16[r * cols + k]) as f64 * x[t * cols + k] as f64;
                }
                let exp = s as f32 + bias[r];
                let actual = got[t * rows + r];
                assert!(
                    (actual - exp).abs() <= 1e-3 * (1.0 + exp.abs()),
                    "f16 gemm_f32 t={} r={}: {} vs {}",
                    t,
                    r,
                    actual,
                    exp
                );
            }
        }
    }
}

#[test]
fn test_ggml_backend_parity() {
    let mut ggml = match nexus::core::ggml_ops::GgmlBackend::new(4) {
        Some(g) => g,
        None => {
            eprintln!("test_ggml_backend_parity: libggml not installed, skipping");
            return;
        }
    };
    let pool = Some(nexus::platform::Pool::create(4).expect("pool"));

    {
        let (cols, native_cols, rows, n_tokens) = (128usize, 100usize, 34usize, 6usize);
        let row_bytes = (cols / 32) * 18;
        let mut raw = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            for b in 0..(cols / 32) {
                let off = r * row_bytes + b * 18;
                let d = quant::f32_to_f16(0.05 * (1.0 + ((r + b) % 7) as f32));
                raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                for i in 0..16 {
                    raw[off + 2 + i] = ((((r + b + i) * 3) & 0x0F)
                        | ((((r + b + i) * 5 + 1) & 0x0F) << 4)) as u8;
                }
            }
        }
        let mut tq = Tensor::empty();
        tq.type_ = DType::Q4_0;
        tq.ndims = 2;
        tq.dims[0] = cols as u64;
        tq.dims[1] = rows as u64;
        tq.data = raw.as_ptr();
        tq.n_elements = (rows * cols) as u64;

        let mut x = vec![0.0f32; n_tokens * native_cols];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.013).sin();
        }
        let mut bias = vec![0.0f32; rows];
        for (r, v) in bias.iter_mut().enumerate() {
            *v = 0.01 * r as f32;
        }
        let mut deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            unsafe {
                quant::dequantize_row(
                    DType::Q4_0,
                    raw.as_ptr().add(r * row_bytes),
                    deq.as_mut_ptr().add(r * cols),
                    cols,
                );
            }
        }
        let mut got = vec![0.25f32; n_tokens * rows];
        let ok = unsafe {
            ggml.matmul_impl(
                &tq,
                x.as_ptr(),
                native_cols,
                bias.as_ptr(),
                n_tokens,
                got.as_mut_ptr(),
                true,
                &pool,
            )
        };
        assert!(ok, "ggml q4_0 matmul_impl failed");
        for t in 0..n_tokens {
            for r in 0..rows {
                let mut s = 0.0f64;
                let mut l1 = 0.0f64;
                for k in 0..native_cols {
                    let wv = deq[r * cols + k] as f64;
                    let xv = x[t * native_cols + k] as f64;
                    s += wv * xv;
                    l1 += wv.abs() * xv.abs();
                }
                let exp = 0.25 + s as f32 + bias[r];
                let actual = got[t * rows + r];
                assert!(
                    (actual - exp).abs() <= 2e-2 * (1.0 + l1 as f32),
                    "ggml q4_0 t={} r={}: {} vs {} (l1={})",
                    t,
                    r,
                    actual,
                    exp,
                    l1
                );
            }
        }
    }

    {
        let (cols, rows, n_tokens) = (256usize, 34usize, 5usize);
        let row_bytes = 144usize;
        let mut raw = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            let off = r * row_bytes;
            let d = quant::f32_to_f16(0.02 * (1.0 + (r % 5) as f32));
            let dmin = quant::f32_to_f16(0.01 * (1.0 + (r % 3) as f32));
            raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
            raw[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
            for j in 0..12 {
                raw[off + 4 + j] = ((r * 7 + j * 11) & 0x3F) as u8;
            }
            for j in 0..128 {
                raw[off + 16 + j] = ((r + j * 3) & 0xFF) as u8;
            }
        }
        let mut tq = Tensor::empty();
        tq.type_ = DType::Q4K;
        tq.ndims = 2;
        tq.dims[0] = cols as u64;
        tq.dims[1] = rows as u64;
        tq.data = raw.as_ptr();
        tq.n_elements = (rows * cols) as u64;

        let mut x = vec![0.0f32; n_tokens * cols];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.011).cos();
        }
        let mut y0 = vec![0.0f32; n_tokens * rows];
        let mut y1 = vec![0.0f32; n_tokens * rows];
        let jobs = [
            ops::MatmulJob {
                w: tq,
                x: x.as_ptr(),
                n_tokens,
                y: y0.as_mut_ptr(),
                bias: std::ptr::null(),
            },
            ops::MatmulJob {
                w: tq,
                x: x.as_ptr(),
                n_tokens,
                y: y1.as_mut_ptr(),
                bias: std::ptr::null(),
            },
        ];
        let ok = unsafe { ggml.matmul_batch_impl(&jobs, None, false, &pool) };
        assert!(ok, "ggml q4_k matmul_batch_impl failed");
        let mut ref_y = vec![0.0f32; n_tokens * rows];
        unsafe { ops::matmul(&tq, x.as_ptr(), n_tokens, ref_y.as_mut_ptr(), &pool) };
        for i in 0..n_tokens * rows {
            assert_eq!(y0[i], y1[i], "ggml batch shared-X mismatch at {}", i);
            assert!(
                (y0[i] - ref_y[i]).abs() <= 1e-1 * (1.0 + ref_y[i].abs()),
                "ggml q4_k vs c99 idx={}: {} vs {}",
                i,
                y0[i],
                ref_y[i]
            );
        }
    }

    {
        let (cols, r0, r1) = (256usize, 34usize, 34usize);
        let row_bytes = 144usize;
        let mut raw = vec![0u8; (r0 + r1) * row_bytes];
        for r in 0..(r0 + r1) {
            let off = r * row_bytes;
            let d = quant::f32_to_f16(0.015 * (1.0 + (r % 7) as f32));
            let dmin = quant::f32_to_f16(0.01 * (1.0 + (r % 5) as f32));
            raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
            raw[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
            for j in 0..12 {
                raw[off + 4 + j] = ((r * 13 + j * 5) & 0x3F) as u8;
            }
            for j in 0..128 {
                raw[off + 16 + j] = ((r * 3 + j * 7) & 0xFF) as u8;
            }
        }
        let mut w0 = Tensor::empty();
        w0.type_ = DType::Q4K;
        w0.ndims = 2;
        w0.dims[0] = cols as u64;
        w0.dims[1] = r0 as u64;
        w0.data = raw.as_ptr();
        w0.n_elements = (r0 * cols) as u64;

        let mut w1 = w0;
        w1.dims[1] = r1 as u64;
        w1.data = unsafe { raw.as_ptr().add(r0 * row_bytes) };
        w1.n_elements = (r1 * cols) as u64;

        let b0: Vec<f32> = (0..r0).map(|i| 0.02 * i as f32 - 0.1).collect();
        let b1: Vec<f32> = (0..r1).map(|i| -0.015 * i as f32 + 0.2).collect();

        for &n_tokens in &[1usize, 7] {
            let mut x = vec![0.0f32; n_tokens * cols];
            for (i, v) in x.iter_mut().enumerate() {
                *v = ((i as f32) * 0.017).sin();
            }
            let mut y0 = vec![0.0f32; n_tokens * r0];
            let mut y1 = vec![0.0f32; n_tokens * r1];
            let jobs = [
                ops::MatmulJob {
                    w: w0,
                    x: x.as_ptr(),
                    n_tokens,
                    y: y0.as_mut_ptr(),
                    bias: b0.as_ptr(),
                },
                ops::MatmulJob {
                    w: w1,
                    x: x.as_ptr(),
                    n_tokens,
                    y: y1.as_mut_ptr(),
                    bias: b1.as_ptr(),
                },
            ];
            let ok = unsafe { ggml.matmul_batch_impl(&jobs, None, false, &pool) };
            assert!(ok, "ggml fused pair failed at N={}", n_tokens);

            let mut ref0 = vec![0.0f32; n_tokens * r0];
            let mut ref1 = vec![0.0f32; n_tokens * r1];
            unsafe {
                ops::matmul_add_bias(&w0, x.as_ptr(), b0.as_ptr(), n_tokens, ref0.as_mut_ptr(), &pool);
                ops::matmul_add_bias(&w1, x.as_ptr(), b1.as_ptr(), n_tokens, ref1.as_mut_ptr(), &pool);
            }
            for i in 0..n_tokens * r0 {
                assert!(
                    (y0[i] - ref0[i]).abs() <= 1e-1 * (1.0 + ref0[i].abs()),
                    "ggml fused y0 N={} idx={}: {} vs {}",
                    n_tokens,
                    i,
                    y0[i],
                    ref0[i]
                );
            }
            for i in 0..n_tokens * r1 {
                assert!(
                    (y1[i] - ref1[i]).abs() <= 1e-1 * (1.0 + ref1[i].abs()),
                    "ggml fused y1 N={} idx={}: {} vs {}",
                    n_tokens,
                    i,
                    y1[i],
                    ref1[i]
                );
            }
        }
    }
}
