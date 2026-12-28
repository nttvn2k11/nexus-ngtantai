#!/usr/bin/env python3
"""Convert a Nexus safetensors checkpoint to a quantized GGUF file.

Replicates the quantization policy of the published base GGUF
(model-nexus/nexus-3b-chat-q4_k_m.gguf, arch "nexus"):
  - 2D weights with innermost dim divisible by 256  -> Q4_K
  - 2D weights otherwise (mlp.down_proj / experts down) -> Q4_0,
    zero-padding the innermost dim up to a multiple of 32 first
    (9352 -> 9376, 2338 -> 2368, exactly as in the base file)
  - norms, biases, key_lens, lens_gate, log_temperature,
    expert_gain, route_bias, recency.rate             -> F32

gguf-py ships a Q4_K *decoder* but no encoder, so quantize_q4k_rows below
is a from-scratch encoder inverting gguf.quants.Q4_K.get_scale_min /
dequantize_blocks (validated by round-trip tests).

Usage: safetensors_to_gguf_quantized.py <model_dir> <output.gguf>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFValueType, GGUFWriter
from gguf.quants import quantize as gguf_quantize

_SRC_ROOT = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

_VTYPE_MAP = {
    "uint32": GGUFValueType.UINT32,
    "int32": GGUFValueType.INT32,
    "float32": GGUFValueType.FLOAT32,
    "bool": GGUFValueType.BOOL,
    "string": GGUFValueType.STRING,
}

_F32_NAME_HINTS = (
    "layernorm",
    "model.norm.weight",
    "bias",
    "key_lens",
    "lens_gate",
    "log_temperature",
    "expert_gain",
    "route_bias",
    "recency.rate",
)


def quantize_q4k_rows(x: np.ndarray) -> np.ndarray:
    """Quantize float32 rows (cols % 256 == 0) to Q4_K blocks.

    Returns uint8 array of shape (rows, cols // 256 * 144).
    Layout per 256-element super-block (144 bytes): fp16 d, fp16 dmin,
    12 packed scale/min bytes, 128 nibble bytes -- the exact inverse of
    gguf.quants.Q4_K.dequantize_blocks.
    """
    assert x.ndim == 2 and x.shape[1] % 256 == 0, x.shape
    rows, cols = x.shape
    nb_per_row = cols // 256
    blocks = x.reshape(rows * nb_per_row, 256)
    sub = blocks.reshape(-1, 8, 32)
    submin = sub.min(axis=-1)
    submax = sub.max(axis=-1)

    off = -submin
    dmin_super = np.maximum(off.max(axis=1) / 63.0, 0.0)
    m = np.zeros(submin.shape, dtype=np.int64)
    nz = dmin_super > 0
    m[nz] = np.clip(np.rint(off[nz] / dmin_super[nz, None]), 0, 63)
    recon0 = -dmin_super[:, None] * m

    A = np.maximum((submax - recon0) / 15.0, 0.0)
    d_super = A.max(axis=1) / 63.0
    sc = np.zeros(A.shape, dtype=np.int64)
    nzd = d_super > 0
    sc[nzd] = np.clip(np.rint(A[nzd] / d_super[nzd, None]), 0, 63)
    Aprime = d_super[:, None] * sc

    q = np.zeros(sub.shape, dtype=np.uint8)
    valid = Aprime > 0
    if valid.any():
        vals = (sub - recon0[:, :, None]) / np.where(valid, Aprime, 1.0)[:, :, None]
        q = np.where(valid[:, :, None], np.clip(np.rint(vals), 0, 15), 0).astype(np.uint8)

    scb = sc.astype(np.uint8)
    mb = m.astype(np.uint8)
    packed = np.empty((blocks.shape[0], 12), dtype=np.uint8)
    for k in range(4):
        packed[:, k] = (scb[:, k] & 0x3F) | (((scb[:, k + 4] >> 4) & 0x03) << 6)
        packed[:, 4 + k] = (mb[:, k] & 0x3F) | (((mb[:, k + 4] >> 4) & 0x03) << 6)
        packed[:, 8 + k] = (scb[:, k + 4] & 0x0F) | ((mb[:, k + 4] & 0x0F) << 4)

    qs = q.reshape(-1, 4, 2, 32)
    packed_qs = (qs[:, :, 0, :] | (qs[:, :, 1, :] << 4)).reshape(blocks.shape[0], 128)

    d_bytes = d_super.astype(np.float16).view(np.uint8).reshape(-1, 2)
    dm_bytes = dmin_super.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out = np.concatenate([d_bytes, dm_bytes, packed, packed_qs], axis=1)
    return out.reshape(rows, nb_per_row * 144)


def tensor_qtype(name: str, shape: tuple[int, ...]) -> GGMLQuantizationType:
    """Quantization type for a safetensors tensor (torch shape)."""
    if any(h in name for h in _F32_NAME_HINTS):
        return GGMLQuantizationType.F32
    if len(shape) == 2:
        return GGMLQuantizationType.Q4_K if shape[-1] % 256 == 0 else GGMLQuantizationType.Q4_0
    return GGMLQuantizationType.F32


def load_config(model_dir: Path) -> dict:
    with open(model_dir / "config.json") as f:
        return json.load(f)


def load_tokenizer(model_dir: Path) -> dict:
    with open(model_dir / "tokenizer.json") as f:
        return json.load(f)


def kv(writer: GGUFWriter, key: str, val, vtype: str) -> None:
    writer.add_key_value(key, val, _VTYPE_MAP[vtype])


def convert_tensor(tensor: torch.Tensor, qtype: GGMLQuantizationType):
    """Return (gguf_data, raw_shape) for one torch tensor."""
    shape = tuple(int(d) for d in tensor.shape)
    if qtype == GGMLQuantizationType.F32:
        data = tensor.to(dtype=torch.float32).contiguous().numpy()
        return data, None

    assert len(shape) == 2, (shape, qtype)
    rows, cols = shape
    if qtype == GGMLQuantizationType.Q4_0 and cols % 32 != 0:
        cols_padded = ((cols + 31) // 32) * 32
    else:
        cols_padded = cols
    chunks = []
    for start in range(0, rows, 512):
        part = tensor[start : start + 512].to(dtype=torch.float32)
        arr = part.numpy()
        if cols_padded != cols:
            arr = np.pad(arr, ((0, 0), (0, cols_padded - cols)))
        if qtype == GGMLQuantizationType.Q4_K:
            chunks.append(quantize_q4k_rows(arr))
        else:
            chunks.append(gguf_quantize(arr, GGMLQuantizationType.Q4_0))
    data = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
    return data, None


def _init_gguf_writer(
    model_dir: Path,
    output_path: Path,
    *,
    model_name: str,
    kvopt: bool,
) -> GGUFWriter:
    config = load_config(model_dir)
    tok = load_tokenizer(model_dir)

    vocab = tok["model"]["vocab"]
    merges = tok["model"]["merges"]
    added_tokens = tok.get("added_tokens", [])

    id_to_tok = {v: k for k, v in vocab.items()}
    base_size = max(id_to_tok.keys()) + 1 if id_to_tok else 0
    tokens = [id_to_tok.get(i, "") for i in range(base_size)]
    for at in added_tokens:
        tid = at["id"]
        content = at["content"]
        while len(tokens) <= tid:
            tokens.append("")
        tokens[tid] = content

    tok_cfg_path = model_dir / "tokenizer_config.json"
    tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8")) if tok_cfg_path.is_file() else {}
    gen_cfg_path = model_dir / "generation_config.json"
    gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8")) if gen_cfg_path.is_file() else {}

    def _resolve_tok_id(key: str, tok_key: str, default: int | None) -> int | None:
        for src_cfg in (tok_cfg, gen_cfg):
            raw = src_cfg.get(key)
            if isinstance(raw, list):
                raw = next((item for item in raw if item is not None), None)
            if raw is not None:
                return int(raw)
        tok_str = tok_cfg.get(tok_key)
        if isinstance(tok_str, dict):
            tok_str = tok_str.get("content")
        if isinstance(tok_str, str):
            if tok_str in vocab:
                return int(vocab[tok_str])
            for at in added_tokens:
                if at.get("content") == tok_str:
                    return int(at["id"])
        return default

    bos_id = _resolve_tok_id("bos_token_id", "bos_token", 151643)
    eos_id = _resolve_tok_id("eos_token_id", "eos_token", 151645)
    unk_id = _resolve_tok_id("unk_token_id", "unk_token", None)

    fw = GGUFWriter(path=str(output_path), arch="nexus", use_temp_file=True)
    fw.add_name(model_name)

    hidden_size = config["hidden_size"]
    num_layers = config["num_layers"]
    num_heads = config["num_attention_heads"]
    kv_heads = config.get("shared_kv_heads", num_heads)
    head_dim = config["head_dimension"]
    intermediate_size = config["intermediate_size"]
    max_ctx = config["max_context_length"]
    rms_eps = config["rms_norm_eps"]
    rope_theta = config["attention"]["rope_theta"]
    temp_max = config["attention"]["temperature_max"]
    scoring = config["attention"]["scoring"]
    key_lens = config["attention"]["key_lens"]
    lens_gate = config["attention"]["lens_gate"]
    norm_offset = config.get("norm_offset", False)
    scaled_embeddings = config.get("scaled_embeddings", False)
    tie_embeddings = config.get("tie_embeddings", False)
    attention_bias = config.get("attention_bias", False)
    mlp_bias = config.get("mlp_bias", False)

    fw.add_embedding_length(hidden_size)
    fw.add_block_count(num_layers)
    fw.add_head_count(num_heads)
    fw.add_head_count_kv(kv_heads)

    kv(fw, "nexus.attention.head_dimension", head_dim, "uint32")
    kv(fw, "nexus.feed_forward_length", intermediate_size, "uint32")
    kv(fw, "nexus.context_length", max_ctx, "uint32")
    kv(fw, "nexus.attention.layer_norm_rms_epsilon", rms_eps, "float32")
    kv(fw, "nexus.rope.freq_base", rope_theta, "float32")
    kv(fw, "nexus.attention.temperature_max", temp_max, "float32")
    kv(fw, "nexus.attention.scoring", scoring, "string")
    kv(fw, "nexus.attention.key_lens", key_lens, "bool")
    kv(fw, "nexus.attention.lens_gate", lens_gate, "bool")
    kv(fw, "nexus.norm_offset", norm_offset, "bool")
    kv(fw, "nexus.scaled_embeddings", scaled_embeddings, "bool")
    kv(fw, "nexus.tie_embeddings", tie_embeddings, "bool")
    kv(fw, "nexus.attention.attention_bias", attention_bias, "bool")
    kv(fw, "nexus.attention.mlp_bias", mlp_bias, "bool")

    if kvopt:
        kv(fw, "nexus.attention.kv_compress_mode", "direct", "string")
        kv(fw, "nexus.attention.kv_compress_dim", 0, "uint32")
        kv(fw, "nexus.attention.kv_compress_quant", "nf2", "string")
        kv(fw, "nexus.attention.kv_compress_hadamard", True, "bool")
        kv(fw, "nexus.attention.kv_compress_unit_norm", False, "bool")
        kv(fw, "nexus.attention.kv_share_group_size", 1, "uint32")
        kv(fw, "nexus.attention.kv_compress_sink_tokens", 4, "uint32")
        kv(fw, "nexus.attention.kv_compress_recent_tokens", 1024, "uint32")
        kv(fw, "nexus.attention.kv_compress_pool_stride", 16, "uint32")

    moe = config.get("moe", {})
    num_experts = moe.get("num_experts", 0)
    num_experts_per_tok = moe.get("num_experts_per_tok", 0)
    moe_ffn = moe.get("moe_intermediate_size", intermediate_size)
    expert_layer_step = moe.get("expert_layer_step", 1)
    dense_layers = moe.get("dense_layers", [])
    route_bias_enable = moe.get("route_bias_enable", False)
    shared_expert = moe.get("shared_expert", False)
    shared_gate = moe.get("shared_expert_gate", False)

    kv(fw, "nexus.expert_count", num_experts, "uint32")
    kv(fw, "nexus.expert_used_count", num_experts_per_tok, "uint32")
    kv(fw, "nexus.expert_feed_forward_length", moe_ffn, "uint32")
    kv(fw, "nexus.moe.dense_equivalent", moe.get("dense_equivalent", False), "bool")
    kv(fw, "nexus.moe.dense_layers", ",".join(str(d) for d in dense_layers), "string")
    kv(fw, "nexus.moe.route_bias_enable", route_bias_enable, "bool")
    kv(fw, "nexus.moe.shared_expert", shared_expert, "bool")
    kv(fw, "nexus.moe.shared_expert_gate", shared_gate, "bool")
    kv(fw, "nexus.moe.expert_layer_step", expert_layer_step, "int32")

    ced = config.get("ced", {})
    kv(fw, "nexus.ced.enabled", ced.get("enabled", False), "bool")
    kv(fw, "nexus.ced.encoder_layers", ced.get("encoder_layers", 0), "int32")
    kv(fw, "nexus.ced.share_global_kv", ced.get("share_global_kv", False), "bool")
    kv(fw, "nexus.ced.value_lens", ced.get("value_lens", False), "bool")

    fw.add_tokenizer_model("gpt2")
    fw.add_token_list(tokens)
    merge_strs = [f"{m[0]} {m[1]}" if isinstance(m, (list, tuple)) else str(m) for m in merges]
    fw.add_token_merges(merge_strs)
    if bos_id is not None:
        fw.add_bos_token_id(bos_id)
    if eos_id is not None:
        fw.add_eos_token_id(eos_id)
    if unk_id is not None and unk_id >= 0:
        fw.add_unk_token_id(unk_id)
    return fw


def export_model_to_gguf(
    model: torch.nn.Module,
    ckpt_dir: Path,
    output_path: Path,
    *,
    model_name: str = "Nexus-3B-Chat-K2P-VN",
    kvopt: bool = True,
    verbose: bool = False,
) -> Path:
    """Stream an in-memory nexusForCausalLM directly into a quantized Q4_K / Q4_0 GGUF.

    Uses the exact inverse of `model.loading._nexus_moe_load_plan` so no 7 GiB
    intermediate `model.safetensors` needs to be written to disk.
    """
    from model.loading import _nexus_moe_load_plan, _nexus_source_shape

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fw = _init_gguf_writer(ckpt_dir, output_path, model_name=model_name, kvopt=kvopt)
    plan, config = _nexus_moe_load_plan(model)
    state = model.state_dict()

    named_tensors: list[tuple[str, torch.Tensor]] = []
    for target, sources in plan:
        value = state[target].detach()
        if len(sources) == 1:
            named_tensors.append((sources[0], value))
        else:
            widths = [s[0] for s in _nexus_source_shape(tuple(value.shape), len(sources), config)]
            offset = 0
            for src, width in zip(sources, widths, strict=True):
                named_tensors.append((src, value[offset : offset + width]))
                offset += width
    named_tensors.sort(key=lambda pair: pair[0])

    total = len(named_tensors)
    for idx, (key, tensor) in enumerate(named_tensors, start=1):
        cpu_t = tensor.to(device="cpu").contiguous()
        shape = tuple(int(d) for d in cpu_t.shape)
        qtype = tensor_qtype(key, shape)
        data, raw_shape = convert_tensor(cpu_t, qtype)
        fw.add_tensor(name=key, tensor=data, raw_shape=raw_shape, raw_dtype=qtype)
        if verbose or idx == 1 or idx % 100 == 0 or idx == total:
            print(f"  [{idx}/{total}] {qtype.name:5s} {key} shape={shape}", flush=True)
        del cpu_t, data

    fw.write_header_to_file()
    fw.write_kv_data_to_file()
    fw.write_tensors_to_file()
    fw.close()
    print(f"\nDone: {output_path} ({output_path.stat().st_size / 2**30:.2f} GiB)", flush=True)
    return output_path


def export_safetensors_to_gguf(
    model_dir: Path,
    output_path: Path,
    *,
    model_name: str = "Nexus-3B-Chat-K2P-VN",
    kvopt: bool = True,
    verbose: bool = False,
) -> Path:
    """Quantize a Nexus safetensors directory directly to Q4_K / Q4_0 GGUF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fw = _init_gguf_writer(model_dir, output_path, model_name=model_name, kvopt=kvopt)

    from model.config import ModelConfig
    from model.loading import _open_hf_safetensors_merged

    safetensors_path = model_dir / "model.safetensors"
    model_config = ModelConfig.from_json(model_dir / "config.json")
    with _open_hf_safetensors_merged(safetensors_path, model_config) as sf:
        keys = list(sf.keys())
        for idx, key in enumerate(keys, start=1):
            tensor = sf.get_tensor(key)
            shape = tuple(int(d) for d in tensor.shape)
            qtype = tensor_qtype(key, shape)
            data, raw_shape = convert_tensor(tensor, qtype)
            fw.add_tensor(name=key, tensor=data, raw_shape=raw_shape, raw_dtype=qtype)
            if verbose or idx == 1 or idx % 100 == 0 or idx == len(keys):
                print(
                    f"  [{idx}/{len(keys)}] {qtype.name:5s} {key} shape={shape}",
                    flush=True,
                )
            del tensor, data

    fw.write_header_to_file()
    fw.write_kv_data_to_file()
    fw.write_tensors_to_file()
    fw.close()

    print(f"\nDone: {output_path} ({output_path.stat().st_size / 2**30:.2f} GiB)", flush=True)
    return output_path


def main() -> int:
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <model_dir> <output.gguf> [--no-kvopt] [--name NAME]")
        return 1
    model_dir = Path(sys.argv[1])
    output_path = Path(sys.argv[2])
    kvopt = "--no-kvopt" not in sys.argv[3:]
    name = "Nexus-3B-Chat-K2P-VN"
    if "--name" in sys.argv[3:]:
        i = sys.argv.index("--name")
        if i + 1 < len(sys.argv):
            name = sys.argv[i + 1]
    export_safetensors_to_gguf(model_dir, output_path, model_name=name, kvopt=kvopt, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
