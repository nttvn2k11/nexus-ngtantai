#!/usr/bin/env python3
"""Stream-convert a Nexus GGUF model to a Hugging Face / Nexus safetensors checkpoint."""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any

import gguf
import numpy as np
import torch
from gguf.quants import dequantize as gguf_dequantize

_SRC_ROOT = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from model.config import (  # noqa: E402
    AttentionConfig,
    CEDConfig,
    ModelConfig,
    MoEConfig,
    RecencyConfig,
)
from model.core.model import nexusForCausalLM  # noqa: E402
from model.loading import (  # noqa: E402
    _nexus_moe_load_plan,
    _nexus_source_shape,
    inspect_hf_nexus_moe_safetensors,
)

_DTYPE_SPECS: dict[str, tuple[str, torch.dtype, int]] = {
    "bfloat16": ("BF16", torch.bfloat16, 2),
    "bf16": ("BF16", torch.bfloat16, 2),
    "float16": ("F16", torch.float16, 2),
    "fp16": ("F16", torch.float16, 2),
    "float32": ("F32", torch.float32, 4),
    "fp32": ("F32", torch.float32, 4),
}

_QWEN2_SPLIT_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def _get_field(reader: gguf.GGUFReader, key: str, default: Any = None) -> Any:
    field = reader.fields.get(key)
    return field.contents() if field is not None else default


def _clean_float32(value: float) -> float:
    return float(f"{float(value):.6g}")


def build_model_config_from_gguf(reader: gguf.GGUFReader) -> ModelConfig:
    arch = str(_get_field(reader, "general.architecture", ""))
    if arch != "nexus":
        raise ValueError(f"Unsupported GGUF architecture {arch!r}; expected 'nexus'")

    tensors_by_name = {t.name: t for t in reader.tensors}
    embed = tensors_by_name.get("model.embed_tokens.weight")
    if embed is None:
        raise ValueError("GGUF is missing model.embed_tokens.weight")
    vocab_size = int(embed.shape[1])

    hidden_size = int(_get_field(reader, "nexus.embedding_length"))
    num_layers = int(_get_field(reader, "nexus.block_count"))
    num_heads = int(_get_field(reader, "nexus.attention.head_count"))
    kv_heads = int(_get_field(reader, "nexus.attention.head_count_kv", num_heads))
    head_dim = int(_get_field(reader, "nexus.attention.head_dimension", hidden_size // num_heads))
    intermediate_size = int(_get_field(reader, "nexus.feed_forward_length"))
    max_context_length = int(_get_field(reader, "nexus.context_length"))
    rms_norm_eps = _clean_float32(
        float(_get_field(reader, "nexus.attention.layer_norm_rms_epsilon", 1e-6))
    )
    rope_theta = _clean_float32(float(_get_field(reader, "nexus.rope.freq_base", 10_000.0)))
    temperature_max = _clean_float32(
        float(_get_field(reader, "nexus.attention.temperature_max", 16.0))
    )

    scoring = str(_get_field(reader, "nexus.attention.scoring", "lens_dot"))
    key_lens = bool(_get_field(reader, "nexus.attention.key_lens", False))
    lens_gate = bool(_get_field(reader, "nexus.attention.lens_gate", False))
    norm_offset = bool(_get_field(reader, "nexus.norm_offset", False))
    scaled_embeddings = bool(_get_field(reader, "nexus.scaled_embeddings", False))
    tie_embeddings = bool(_get_field(reader, "nexus.tie_embeddings", False))

    attention_bias = "model.layers.0.self_attn.q_proj.bias" in tensors_by_name
    mlp_bias = any(".mlp." in name and name.endswith(".bias") for name in tensors_by_name)
    parallel_residual = "model.layers.0.post_attention_layernorm.weight" not in tensors_by_name
    normalized_residual_stream = (
        "model.layers.0.pre_feedforward_layernorm.weight" in tensors_by_name
    )
    residual_scale = "model.layers.0.attention_residual_scale.scale" in tensors_by_name
    qk_norm = "model.layers.0.self_attn.q_norm.weight" in tensors_by_name
    output_gate = "model.layers.0.self_attn.output_gate.weight" in tensors_by_name
    has_recency = any(name.endswith(".self_attn.recency.rate") for name in tensors_by_name)

    expert_count = int(_get_field(reader, "nexus.expert_count", 0))
    if expert_count >= 2:
        expert_used_count = int(_get_field(reader, "nexus.expert_used_count", expert_count))
        moe_ffn = int(_get_field(reader, "nexus.expert_feed_forward_length", intermediate_size))
        dense_spec = str(_get_field(reader, "nexus.moe.dense_layers", ""))
        dense_layers = tuple(int(item.strip()) for item in dense_spec.split(",") if item.strip())
        route_bias_enable = any(name.endswith(".mlp.route_bias") for name in tensors_by_name)
        shared_expert = any(".mlp.shared_expert." in name for name in tensors_by_name)
        shared_gate = any(name.endswith(".mlp.shared_gate.weight") for name in tensors_by_name)
        expert_layer_step = int(_get_field(reader, "nexus.moe.expert_layer_step", 1))
        moe_cfg = MoEConfig(
            num_experts=expert_count,
            num_experts_per_tok=expert_used_count,
            moe_intermediate_size=moe_ffn,
            expert_layer_step=expert_layer_step,
            dense_layers=dense_layers,
            normalize_expert_weights=True,
            shared_expert=shared_expert,
            shared_expert_gate=shared_gate,
            route_bias_enable=route_bias_enable,
        )
    else:
        moe_cfg = MoEConfig(
            num_experts=2,
            dense_layers=tuple(range(num_layers)),
        )

    ced_enabled = bool(_get_field(reader, "nexus.ced.enabled", False))
    ced_encoder_layers = int(_get_field(reader, "nexus.ced.encoder_layers", 0))
    ced_share_global_kv = bool(_get_field(reader, "nexus.ced.share_global_kv", False))
    ced_value_lens = bool(_get_field(reader, "nexus.ced.value_lens", False))

    return ModelConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_attention_heads=num_heads,
        shared_kv_heads=kv_heads,
        head_dimension=head_dim,
        intermediate_size=intermediate_size,
        max_context_length=max_context_length,
        rms_norm_eps=rms_norm_eps,
        tie_embeddings=tie_embeddings,
        attention_bias=attention_bias,
        mlp_bias=mlp_bias,
        parallel_residual=parallel_residual,
        norm_style="plain",
        norm_offset=norm_offset,
        normalized_residual_stream=normalized_residual_stream,
        scaled_embeddings=scaled_embeddings,
        residual_scale=residual_scale,
        logit_scale=1.0,
        activation="silu",
        recency=RecencyConfig(mode="log_distance" if has_recency else "none"),
        attention=AttentionConfig(
            dropout=0.0,
            use_flash_attention=True,
            use_sliding_window=False,
            sliding_window=None,
            layer_window_pattern="",
            layer_position_pattern="rope",
            rope_theta=rope_theta,
            key_lens=key_lens,
            lens_gate=lens_gate,
            temperature_max=temperature_max,
            latent_kv_enable=False,
            attention_type="softmax",
            scoring=scoring,
            qk_norm=qk_norm,
            output_gate=output_gate,
            sparse_enable=False,
        ),
        moe=moe_cfg,
        ced=CEDConfig(
            enabled=ced_enabled,
            encoder_layers=ced_encoder_layers if ced_enabled else 0,
            share_global_kv=ced_share_global_kv if ced_enabled else False,
            value_lens=ced_value_lens if ced_enabled else False,
        ),
    )


def expected_nexus_shapes(config: ModelConfig) -> dict[str, tuple[int, ...]]:
    with torch.device("meta"):
        model = nexusForCausalLM(config)
    plan, _ = _nexus_moe_load_plan(model)
    state = model.state_dict()
    expected: dict[str, tuple[int, ...]] = {}
    for target, sources in plan:
        target_shape = tuple(int(d) for d in state[target].shape)
        source_shapes = _nexus_source_shape(target_shape, len(sources), config)
        for source, source_shape in zip(sources, source_shapes, strict=True):
            expected[source] = tuple(int(d) for d in source_shape)
    return expected


def export_tokenizer_from_gguf(reader: gguf.GGUFReader, output_dir: Path) -> bool:
    tokens = _get_field(reader, "tokenizer.ggml.tokens")
    merges = _get_field(reader, "tokenizer.ggml.merges")
    if not tokens or not merges:
        return False

    tokens_list = [str(tok) for tok in tokens]
    merges_list = [
        f"{merge[0]} {merge[1]}" if isinstance(merge, (list, tuple)) else str(merge)
        for merge in merges
    ]
    bos_id = int(_get_field(reader, "tokenizer.ggml.bos_token_id", 151643))
    eos_id = int(_get_field(reader, "tokenizer.ggml.eos_token_id", 151645))
    token_types = _get_field(reader, "tokenizer.ggml.token_type")

    if isinstance(token_types, (list, tuple)) and len(token_types) == len(tokens_list):
        special_ids = {idx for idx, ttype in enumerate(token_types) if int(ttype) in {3, 4}}
        vocab = {tok: idx for idx, tok in enumerate(tokens_list) if idx not in special_ids}
        added_tokens = [
            {
                "id": idx,
                "content": tokens_list[idx],
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for idx in sorted(special_ids)
        ]
    else:
        special_start = min(bos_id, eos_id)
        if not (0 < special_start <= len(tokens_list)):
            special_start = len(tokens_list)
        vocab = {tok: idx for idx, tok in enumerate(tokens_list[:special_start])}
        added_tokens = [
            {
                "id": idx,
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for idx, tok in enumerate(tokens_list[special_start:], start=special_start)
        ]
    merge_pairs = [entry.split(" ", 1) for entry in merges_list]

    tokenizer_payload = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": _QWEN2_SPLIT_REGEX},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merge_pairs,
        },
    }
    (output_dir / "tokenizer.json").write_text(
        json.dumps(tokenizer_payload, ensure_ascii=False),
        encoding="utf-8",
    )

    bos_tok = tokens_list[bos_id] if 0 <= bos_id < len(tokens_list) else "<|endoftext|>"
    eos_tok = tokens_list[eos_id] if 0 <= eos_id < len(tokens_list) else "<|im_end|>"
    additional_special = [
        item["content"] for item in added_tokens if item["id"] not in {bos_id, eos_id}
    ]
    tokenizer_config = {
        "tokenizer_class": "Qwen2Tokenizer",
        "bos_token": bos_tok,
        "eos_token": eos_tok,
        "pad_token": bos_tok,
        "unk_token": None,
        "clean_up_tokenization_spaces": False,
        "model_max_length": int(_get_field(reader, "nexus.context_length", 131072)),
        "additional_special_tokens": additional_special,
    }
    (output_dir / "tokenizer_config.json").write_text(
        json.dumps(tokenizer_config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    special_tokens_map = {
        "bos_token": bos_tok,
        "eos_token": eos_tok,
        "pad_token": bos_tok,
        "additional_special_tokens": additional_special,
    }
    (output_dir / "special_tokens_map.json").write_text(
        json.dumps(special_tokens_map, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    added_tokens_map = {item["content"]: item["id"] for item in added_tokens}
    (output_dir / "added_tokens.json").write_text(
        json.dumps(added_tokens_map, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    generation_config = {
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "pad_token_id": bos_id,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "repetition_penalty": 1.05,
    }
    (output_dir / "generation_config.json").write_text(
        json.dumps(generation_config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return True


def _array_to_le_bytes(array: np.ndarray, torch_dtype: torch.dtype) -> bytes:
    tensor = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
    if torch_dtype != torch.float32:
        tensor = tensor.to(dtype=torch_dtype)
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


def convert_gguf_to_safetensors(
    src: Path,
    dst: Path,
    *,
    dtype: str = "bfloat16",
    chunk_rows: int = 2048,
    overwrite: bool = False,
    verify: bool = True,
) -> Path:
    spec = _DTYPE_SPECS.get(dtype.lower())
    if spec is None:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(_DTYPE_SPECS)}")
    st_dtype_name, torch_dtype, elem_bytes = spec
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")

    is_single_file = dst.suffix == ".safetensors"
    output_dir = dst.parent if is_single_file else dst
    safetensors_path = dst if is_single_file else dst / "model.safetensors"

    if safetensors_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {safetensors_path}; pass --overwrite to replace"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    reader = gguf.GGUFReader(str(src))
    arch = str(_get_field(reader, "general.architecture", ""))
    config: ModelConfig | None = None
    expected_shapes: dict[str, tuple[int, ...]] = {}
    if arch == "nexus":
        config = build_model_config_from_gguf(reader)
        expected_shapes = expected_nexus_shapes(config)

    tensor_plan: list[tuple[gguf.ReaderTensor, tuple[int, ...], int]] = []
    header: dict[str, Any] = {
        "__metadata__": {
            "format": "pt",
            "source_gguf": src.name,
            "source_architecture": arch or "unknown",
            "converted_dtype": st_dtype_name,
        }
    }
    offset = 0
    unpadded_count = 0
    for tensor in sorted(reader.tensors, key=lambda item: item.name):
        raw_shape = tuple(int(dim) for dim in reversed(tensor.shape))
        target_shape = expected_shapes.get(tensor.name, raw_shape)
        if target_shape != raw_shape:
            if (
                len(raw_shape) == 2
                and len(target_shape) == 2
                and raw_shape[0] == target_shape[0]
                and raw_shape[1] > target_shape[1]
            ):
                unpadded_count += 1
            else:
                raise ValueError(
                    f"Incompatible shape for {tensor.name}: GGUF has {raw_shape}, "
                    f"expected {target_shape}"
                )
        numel = 1
        for dim in target_shape:
            numel *= dim
        nbytes = numel * elem_bytes
        header[tensor.name] = {
            "dtype": st_dtype_name,
            "shape": list(target_shape),
            "data_offsets": [offset, offset + nbytes],
        }
        tensor_plan.append((tensor, target_shape, nbytes))
        offset += nbytes

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad
    total_file_bytes = 8 + len(header_bytes) + offset

    existing_bytes = safetensors_path.stat().st_size if safetensors_path.exists() else 0
    free_bytes = shutil.disk_usage(output_dir).free + existing_bytes
    reserve_bytes = 64 * 1024 * 1024
    if total_file_bytes + reserve_bytes > free_bytes:
        raise OSError(
            f"Insufficient disk space in {output_dir}: need {total_file_bytes / (1024**3):.2f} GiB "
            f"(+64 MiB reserve), only {free_bytes / (1024**3):.2f} GiB available"
        )
    if overwrite and safetensors_path.exists():
        safetensors_path.unlink()

    print(
        f"Converting {src.name} -> {safetensors_path} "
        f"({len(tensor_plan)} tensors, dtype={st_dtype_name}, "
        f"size={total_file_bytes / (1024**3):.3f} GiB, unpadded={unpadded_count})",
        flush=True,
    )

    t0 = time.monotonic()
    written_payload = 0
    nonzero_padding_warnings = 0
    try:
        with safetensors_path.open("wb") as handle:
            handle.write(struct.pack("<Q", len(header_bytes)))
            handle.write(header_bytes)

            for idx, (tensor, target_shape, expected_nbytes) in enumerate(tensor_plan):
                tensor_written = 0
                is_quantized = tensor.tensor_type not in (
                    gguf.GGMLQuantizationType.F32,
                    gguf.GGMLQuantizationType.F16,
                    gguf.GGMLQuantizationType.BF16,
                )

                if len(target_shape) == 2 and is_quantized:
                    rows, target_cols = target_shape
                    if tensor.data.shape[0] != rows:
                        raise ValueError(
                            f"{tensor.name}: quantized row count {tensor.data.shape[0]} != {rows}"
                        )
                    for row_start in range(0, rows, chunk_rows):
                        row_end = min(row_start + chunk_rows, rows)
                        chunk = gguf_dequantize(
                            tensor.data[row_start:row_end],
                            tensor.tensor_type,
                        )
                        if chunk.shape[1] > target_cols:
                            tail = chunk[:, target_cols:]
                            if nonzero_padding_warnings < 5 and float(np.abs(tail).max()) > 1e-6:
                                print(
                                    f"Warning: non-zero padding in {tensor.name}: "
                                    f"max={float(np.abs(tail).max()):.6g}",
                                    file=sys.stderr,
                                )
                                nonzero_padding_warnings += 1
                            chunk = chunk[:, :target_cols]
                        raw = _array_to_le_bytes(chunk, torch_dtype)
                        handle.write(raw)
                        tensor_written += len(raw)
                else:
                    if is_quantized or tensor.tensor_type == gguf.GGMLQuantizationType.BF16:
                        arr = gguf_dequantize(tensor.data, tensor.tensor_type)
                    else:
                        arr = np.asarray(tensor.data, dtype=np.float32)
                    if arr.shape != target_shape:
                        if (
                            arr.ndim == 2
                            and len(target_shape) == 2
                            and arr.shape[0] == target_shape[0]
                            and arr.shape[1] > target_shape[1]
                        ):
                            arr = arr[:, : target_shape[1]]
                        else:
                            arr = arr.reshape(target_shape)
                    raw = _array_to_le_bytes(arr, torch_dtype)
                    handle.write(raw)
                    tensor_written += len(raw)

                if tensor_written != expected_nbytes:
                    raise RuntimeError(
                        f"Byte count mismatch for {tensor.name}: "
                        f"wrote {tensor_written}, expected {expected_nbytes}"
                    )
                written_payload += tensor_written
                if (idx + 1) % 100 == 0 or idx + 1 == len(tensor_plan):
                    elapsed = time.monotonic() - t0
                    pct = 100.0 * written_payload / max(offset, 1)
                    print(
                        f"  [{idx + 1}/{len(tensor_plan)}] {pct:5.1f}% "
                        f"({written_payload / (1024**3):.2f}/{offset / (1024**3):.2f} GiB) "
                        f"in {elapsed:.1f}s",
                        flush=True,
                    )
    except Exception:
        safetensors_path.unlink(missing_ok=True)
        raise

    if written_payload != offset:
        raise RuntimeError(f"Total payload mismatch: wrote {written_payload}, expected {offset}")

    if not is_single_file:
        if config is not None:
            (output_dir / "config.json").write_text(
                json.dumps(config.to_dict(), indent=2),
                encoding="utf-8",
            )
        exported_tok = export_tokenizer_from_gguf(reader, output_dir)
        if exported_tok:
            print(f"Exported tokenizer files to {output_dir}", flush=True)

        if verify and config is not None:
            with torch.device("meta"):
                meta_model = nexusForCausalLM(config)
            inspection = inspect_hf_nexus_moe_safetensors(meta_model, output_dir)
            if not inspection.is_compatible:
                raise RuntimeError(
                    "Converted safetensors failed Nexus compatibility check: "
                    f"missing={len(inspection.missing_keys)}, "
                    f"unexpected={len(inspection.unexpected_keys)}, "
                    f"shape_mismatches={len(inspection.shape_mismatches)}, "
                    f"dtype_mismatches={len(inspection.dtype_mismatches)}"
                )
            print(
                f"Verified Nexus safetensors compatibility: "
                f"{len(inspection.source_keys)} tensors, 0 missing, 0 unexpected, "
                f"0 shape mismatches, 0 dtype mismatches",
                flush=True,
            )

    elapsed = time.monotonic() - t0
    print(f"Done in {elapsed:.1f}s -> {dst}", flush=True)
    return safetensors_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stream-convert a Nexus GGUF model to safetensors (+ config & tokenizer)."
    )
    parser.add_argument("--src", type=Path, required=True, help="Source .gguf file")
    parser.add_argument(
        "--dst",
        type=Path,
        required=True,
        help="Destination directory (full checkpoint) or .safetensors file path",
    )
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
        help="Target tensor dtype (default: bfloat16)",
    )
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=2048,
        help="Row chunk size when streaming 2D quantized tensors (default: 2048)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output")
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip Nexus safetensors schema verification",
    )
    args = parser.parse_args(argv)
    convert_gguf_to_safetensors(
        args.src,
        args.dst,
        dtype=args.dtype,
        chunk_rows=args.chunk_rows,
        overwrite=args.overwrite,
        verify=not args.no_verify,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
