//! Simple, zero-dependency binary checkpoint save/load for NexusModel.

use crate::config::ModelConfig;
use crate::model::{LayerWeights, NexusModel};
use crate::tensor::Tensor;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Result, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"NXTRN001";

fn write_u64(w: &mut impl Write, v: u64) -> Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn read_u64(r: &mut impl Read) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn write_f32_slice(w: &mut impl Write, s: &[f32]) -> Result<()> {
    write_u64(w, s.len() as u64)?;
    for &v in s {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_f32_vec(r: &mut impl Read) -> Result<Vec<f32>> {
    let len = read_u64(r)? as usize;
    let mut out = vec![0.0f32; len];
    let mut b = [0u8; 4];
    for v in &mut out {
        r.read_exact(&mut b)?;
        *v = f32::from_le_bytes(b);
    }
    Ok(out)
}

pub fn save_checkpoint(model: &NexusModel, path: impl AsRef<Path>) -> Result<()> {
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    w.write_all(MAGIC)?;
    let c = &model.cfg;
    for &v in &[
        c.vocab_size,
        c.hidden_size,
        c.num_layers,
        c.num_heads,
        c.num_kv_heads,
        c.head_dim,
        c.intermediate_size,
        c.max_seq_len,
    ] {
        write_u64(&mut w, v as u64)?;
    }
    w.write_all(&c.rms_norm_eps.to_le_bytes())?;

    write_f32_slice(&mut w, &model.tok_embed.data)?;
    write_f32_slice(&mut w, &model.lm_head.data)?;
    write_f32_slice(&mut w, &model.final_norm)?;
    for l in &model.layers {
        write_f32_slice(&mut w, &l.attn_norm)?;
        write_f32_slice(&mut w, &l.wq.data)?;
        write_f32_slice(&mut w, &l.wk.data)?;
        write_f32_slice(&mut w, &l.wv.data)?;
        write_f32_slice(&mut w, &l.wo.data)?;
        write_f32_slice(&mut w, &l.ffn_norm)?;
        write_f32_slice(&mut w, &l.w_gate.data)?;
        write_f32_slice(&mut w, &l.w_up.data)?;
        write_f32_slice(&mut w, &l.w_down.data)?;
    }
    w.flush()
}

pub fn load_checkpoint(path: impl AsRef<Path>) -> Result<NexusModel> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid checkpoint magic header",
        ));
    }
    let vocab_size = read_u64(&mut r)? as usize;
    let hidden_size = read_u64(&mut r)? as usize;
    let num_layers = read_u64(&mut r)? as usize;
    let num_heads = read_u64(&mut r)? as usize;
    let num_kv_heads = read_u64(&mut r)? as usize;
    let head_dim = read_u64(&mut r)? as usize;
    let intermediate_size = read_u64(&mut r)? as usize;
    let max_seq_len = read_u64(&mut r)? as usize;
    let mut eps_b = [0u8; 4];
    r.read_exact(&mut eps_b)?;
    let rms_norm_eps = f32::from_le_bytes(eps_b);

    let cfg = ModelConfig {
        vocab_size,
        hidden_size,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        intermediate_size,
        max_seq_len,
        rms_norm_eps,
    };

    let h = cfg.hidden_size;
    let q = cfg.num_heads * cfg.head_dim;
    let kv = cfg.num_kv_heads * cfg.head_dim;
    let inter = cfg.intermediate_size;

    let tok_embed = Tensor::from_vec(read_f32_vec(&mut r)?, cfg.vocab_size, h);
    let lm_head = Tensor::from_vec(read_f32_vec(&mut r)?, cfg.vocab_size, h);
    let final_norm = read_f32_vec(&mut r)?;

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for _ in 0..cfg.num_layers {
        layers.push(LayerWeights {
            attn_norm: read_f32_vec(&mut r)?,
            wq: Tensor::from_vec(read_f32_vec(&mut r)?, q, h),
            wk: Tensor::from_vec(read_f32_vec(&mut r)?, kv, h),
            wv: Tensor::from_vec(read_f32_vec(&mut r)?, kv, h),
            wo: Tensor::from_vec(read_f32_vec(&mut r)?, h, q),
            ffn_norm: read_f32_vec(&mut r)?,
            w_gate: Tensor::from_vec(read_f32_vec(&mut r)?, inter, h),
            w_up: Tensor::from_vec(read_f32_vec(&mut r)?, inter, h),
            w_down: Tensor::from_vec(read_f32_vec(&mut r)?, h, inter),
        });
    }

    Ok(NexusModel {
        cfg,
        tok_embed,
        layers,
        final_norm,
        lm_head,
    })
}
