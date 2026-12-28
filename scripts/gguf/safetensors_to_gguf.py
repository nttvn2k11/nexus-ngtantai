#!/usr/bin/env python3
"""Convert a Nexus safetensors checkpoint to a GGUF file (FP16)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFValueType, GGUFWriter

_SRC_ROOT = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))


_VTYPE_MAP = {
    "int32": GGUFValueType.INT32,
    "uint32": GGUFValueType.UINT32,
    "float32": GGUFValueType.FLOAT32,
    "bool": GGUFValueType.BOOL,
    "string": GGUFValueType.STRING,
}


def load_config(model_dir: Path) -> dict:
    with open(model_dir / "config.json") as f:
        return json.load(f)


def load_tokenizer(model_dir: Path) -> dict:
    with open(model_dir / "tokenizer.json") as f:
        return json.load(f)


def kv(writer: GGUFWriter, key: str, val, vtype: str) -> None:
    writer.add_key_value(key, val, _VTYPE_MAP[vtype])


def main() -> int:
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <model_dir> <output.gguf>")
        return 1

    model_dir = Path(sys.argv[1])
    output_path = Path(sys.argv[2])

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

    def _resolve_token_id(key: str, tok_key: str, default: int | None) -> int | None:
        raw = tok_cfg.get(key)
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

    bos_id = _resolve_token_id("bos_token_id", "bos_token", 151643)
    eos_id = _resolve_token_id("eos_token_id", "eos_token", 151645)
    unk_id = _resolve_token_id("unk_token_id", "unk_token", None)

    fw = GGUFWriter(path=str(output_path), arch="nexus", use_temp_file=True)
    fw.add_name("Nexus-3B-Chat")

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

    from safetensors import safe_open

    safetensors_path = model_dir / "model.safetensors"
    with safe_open(str(safetensors_path), framework="pt") as sf:
        for key in sf.keys():
            tensor = sf.get_tensor(key)
            tensor = tensor.to(dtype=torch.float16).contiguous()
            data = tensor.numpy().astype(np.float16)

            fw.add_tensor(name=key, tensor=data)
            print(f"  Added {key} shape={data.shape}", flush=True)

    fw.write_header_to_file()
    fw.write_kv_data_to_file()
    fw.write_tensors_to_file()
    fw.close()

    print(f"\nDone: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
