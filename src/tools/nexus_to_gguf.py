#!/usr/bin/env python3
"""Convert a nexus safetensors checkpoint to a nexus-arch GGUF (Q4_0 weights)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=root / "model-nexus" / "nexus-3b-chat",
        help="nexus safetensors checkpoint directory",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=root / "model-nexus" / "nexus-3b-chat-q4_0.gguf",
        help="output Q4_0 GGUF file path",
    )
    return parser


def convert(model_dir: Path, out: Path) -> None:
    import numpy as np
    import torch
    from gguf import GGMLQuantizationType, GGUFWriter
    from gguf.quants import quantize as gguf_quantize
    from safetensors import safe_open

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    mcfg = cfg["model"] if "model" in cfg else cfg
    writer = GGUFWriter(str(out), arch="nexus", use_temp_file=False)

    writer.add_uint32("nexus.context_length", int(mcfg["max_context_length"]))
    writer.add_uint32("nexus.embedding_length", int(mcfg["hidden_size"]))
    writer.add_uint32("nexus.block_count", int(mcfg["num_layers"]))
    writer.add_uint32("nexus.feed_forward_length", int(mcfg["intermediate_size"]))
    writer.add_uint32("nexus.attention.head_count", int(mcfg["num_attention_heads"]))
    writer.add_uint32("nexus.attention.head_count_kv", int(mcfg["shared_kv_heads"]))
    writer.add_float32("nexus.rope.freq_base", float(mcfg["attention"]["rope_theta"]))
    writer.add_uint32("nexus.attention.head_dimension", int(mcfg["head_dimension"]))
    writer.add_float32("nexus.attention.layer_norm_rms_epsilon", float(mcfg["rms_norm_eps"]))
    writer.add_string("nexus.attention.scoring", str(mcfg["attention"]["scoring"]))
    writer.add_bool("nexus.attention.key_lens", bool(mcfg["attention"]["key_lens"]))
    writer.add_bool("nexus.attention.lens_gate", bool(mcfg["attention"]["lens_gate"]))
    writer.add_float32(
        "nexus.attention.temperature_max", float(mcfg["attention"]["temperature_max"])
    )
    writer.add_bool("nexus.norm_offset", bool(mcfg["norm_offset"]))
    writer.add_bool("nexus.scaled_embeddings", bool(mcfg["scaled_embeddings"]))
    writer.add_bool("nexus.tie_embeddings", bool(mcfg["tie_embeddings"]))
    moe = mcfg["moe"]
    writer.add_uint32("nexus.expert_count", int(moe["num_experts"]))
    writer.add_uint32("nexus.expert_used_count", int(moe["num_experts_per_tok"]))
    writer.add_uint32("nexus.expert_feed_forward_length", int(moe["moe_intermediate_size"]))
    writer.add_bool("nexus.moe.dense_equivalent", bool(moe.get("dense_equivalent", False)))
    writer.add_string("nexus.moe.dense_layers", ",".join(str(x) for x in moe["dense_layers"]))

    tok = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = tok["model"]["vocab"]
    added = tok.get("added_tokens", [])
    max_id = max(list(vocab.values()) + [a["id"] for a in added])
    id2tok: list[str] = [""] * (max_id + 1)
    for token, index in vocab.items():
        id2tok[index] = token
    for entry in added:
        id2tok[entry["id"]] = entry["content"]
    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(id2tok)
    merges = tok["model"].get("merges", [])
    writer.add_token_merges(
        [f"{m[0]} {m[1]}" if isinstance(m, (list, tuple)) else str(m) for m in merges]
    )
    gen_path = model_dir / "generation_config.json"
    gen = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.is_file() else {}
    tok_cfg_path = model_dir / "tokenizer_config.json"
    tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8")) if tok_cfg_path.is_file() else {}

    def _first_id(value: object, default: int) -> int:
        if isinstance(value, list):
            for item in value:
                if isinstance(item, (int, str)) and not isinstance(item, bool):
                    return int(item)
            return default
        if isinstance(value, (int, str)) and not isinstance(value, bool):
            return int(value)
        return default

    bos_raw = gen.get("bos_token_id")
    if bos_raw is None:
        bos_raw = tok_cfg.get("bos_token_id")
    eos_raw = gen.get("eos_token_id")
    if eos_raw is None:
        eos_raw = tok_cfg.get("eos_token_id")
    writer.add_bos_token_id(_first_id(bos_raw, 151643))
    writer.add_eos_token_id(_first_id(eos_raw, 151645))

    src = model_dir / "model.safetensors"
    with safe_open(str(src), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        for idx, name in enumerate(keys):
            tensor = handle.get_tensor(name)
            arr = tensor.detach().cpu().to(torch.float32).numpy()
            if arr.ndim == 2:
                pad = (32 - (arr.shape[1] % 32)) % 32
                if pad:
                    arr = np.pad(arr, ((0, 0), (0, pad)), mode="constant")
                packed = gguf_quantize(
                    arr.astype(np.float32, copy=False), GGMLQuantizationType.Q4_0
                )
                writer.add_tensor(
                    name,
                    packed,
                    raw_shape=packed.shape,
                    raw_dtype=GGMLQuantizationType.Q4_0,
                )
            else:
                writer.add_tensor(name, arr.astype(np.float32, copy=False))
            if idx % 50 == 0:
                print(f"{idx}/{len(keys)} {name} {tuple(tensor.shape)}", flush=True)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print("done:", out)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    convert(args.model_dir, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
