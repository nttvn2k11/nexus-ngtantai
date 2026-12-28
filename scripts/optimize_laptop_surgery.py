#!/usr/bin/env python3
"""GGUF surgery & extreme KV-compression laptop optimizer for Nexus models."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import gguf
import numpy as np
from gguf.quants import dequantize as gguf_dequantize

_QUANT_CHOICES = ("none", "int8", "int4", "fp4", "nf4", "nf3", "int2", "nf2", "ternary", "int1")


def _compressed_bytes_per_token_per_layer(
    kv_compress_dim: int,
    kv_compress_quant: str,
    *,
    unit_norm: bool = False,
) -> int:
    scale_bytes = 0 if unit_norm else 2
    if kv_compress_quant == "none":
        return kv_compress_dim * 2
    if kv_compress_quant == "int8":
        return kv_compress_dim + scale_bytes
    if kv_compress_quant in {"int4", "fp4", "nf4"}:
        return (kv_compress_dim + 1) // 2 + scale_bytes
    if kv_compress_quant == "nf3":
        return (kv_compress_dim * 3 + 7) // 8 + scale_bytes
    if kv_compress_quant in {"int2", "nf2"}:
        return (kv_compress_dim + 3) // 4 + scale_bytes
    if kv_compress_quant == "ternary":
        return (kv_compress_dim + 4) // 5 + scale_bytes
    if kv_compress_quant == "int1":
        return (kv_compress_dim + 7) // 8 + scale_bytes
    raise ValueError(f"Unsupported kv_compress_quant: {kv_compress_quant}")


def _copy_metadata(reader: gguf.GGUFReader, writer: gguf.GGUFWriter) -> None:
    skip = {
        "GGUF.version",
        "GGUF.tensor_count",
        "GGUF.kv_count",
        "general.architecture",
        "nexus.attention.kv_compress_dim",
        "nexus.attention.kv_compress_mode",
        "nexus.attention.kv_compress_quant",
        "nexus.attention.kv_compress_hadamard",
        "nexus.attention.kv_compress_unit_norm",
        "nexus.attention.kv_share_group_size",
        "nexus.attention.kv_compress_sink_tokens",
        "nexus.attention.kv_compress_recent_tokens",
        "nexus.attention.kv_compress_pool_stride",
    }
    for key, field in reader.fields.items():
        if key in skip:
            continue
        val = field.contents()
        ftype = field.types[0]
        if ftype == gguf.GGUFValueType.ARRAY:
            nested = len(field.types) > 2 and field.types[1] == gguf.GGUFValueType.ARRAY
            if key == "tokenizer.ggml.merges" and nested:
                val = [" ".join(val[i : i + 2]) for i in range(0, len(val), 2)]
            writer.add_array(key, val)
        elif ftype == gguf.GGUFValueType.STRING:
            writer.add_string(key, str(val))
        elif ftype == gguf.GGUFValueType.BOOL:
            writer.add_bool(key, bool(val))
        elif ftype == gguf.GGUFValueType.UINT32:
            writer.add_uint32(key, int(val))
        elif ftype == gguf.GGUFValueType.INT32:
            writer.add_int32(key, int(val))
        elif ftype == gguf.GGUFValueType.UINT64:
            writer.add_uint64(key, int(val))
        elif ftype == gguf.GGUFValueType.INT64:
            writer.add_int64(key, int(val))
        elif ftype == gguf.GGUFValueType.FLOAT32:
            writer.add_float32(key, float(val))
        elif ftype == gguf.GGUFValueType.FLOAT64:
            writer.add_float64(key, float(val))


def _dequantize_matrix(tensor: gguf.ReaderTensor, out_rows: int, in_cols: int) -> np.ndarray:
    arr = gguf_dequantize(tensor.data, tensor.tensor_type).astype(np.float32, copy=False)
    arr = arr.reshape(out_rows, -1)[:, :in_cols]
    return arr


def svd_kv_factorize(
    w_k: np.ndarray,
    w_v: np.ndarray,
    kv_compress_dim: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Eckart-Young optimal rank-r factorization of stacked [W_k; W_v].

    Returns (w_down [r, emb_len], w_up [2*kv_dim, r], explained_energy_ratio).
    """
    w_kv = np.concatenate(
        [w_k.astype(np.float32, copy=False), w_v.astype(np.float32, copy=False)], axis=0
    )
    u, s, vt = np.linalg.svd(w_kv, full_matrices=False)
    rank = min(kv_compress_dim, s.shape[0])
    total_energy = float(np.sum(s * s))
    kept_energy = float(np.sum(s[:rank] * s[:rank]))
    ratio = kept_energy / total_energy if total_energy > 0.0 else 1.0

    sqrt_s = np.sqrt(np.maximum(s[:rank], 1e-12))
    w_down = np.zeros((kv_compress_dim, w_kv.shape[1]), dtype=np.float32)
    w_up = np.zeros((w_kv.shape[0], kv_compress_dim), dtype=np.float32)
    w_down[:rank, :] = sqrt_s[:, None] * vt[:rank, :]
    w_up[:, :rank] = u[:, :rank] * sqrt_s[None, :]
    return w_down, w_up, ratio


def svd_group_kv_factorize(
    layer_kv_pairs: list[tuple[np.ndarray, np.ndarray]],
    kv_compress_dim: int,
) -> tuple[np.ndarray, list[np.ndarray], float]:
    """Compute Eckart-Young optimal shared W_down and per-layer W_up for a cross-layer KV sharing group.

    Stacks [W_k^(0); W_v^(0); ...; W_k^(G-1); W_v^(G-1)] vertically so a single shared latent
    projection W_down captures the maximum variance across all G layers in the group.
    Returns (w_down [r, emb_len], [w_up_g [2*kv_dim, r] for g in group], explained_energy_ratio).
    """
    if not layer_kv_pairs:
        raise ValueError("layer_kv_pairs must be non-empty")
    stacked_rows: list[np.ndarray] = []
    slices: list[int] = []
    for w_k, w_v in layer_kv_pairs:
        w_kv = np.concatenate(
            [w_k.astype(np.float32, copy=False), w_v.astype(np.float32, copy=False)],
            axis=0,
        )
        stacked_rows.append(w_kv)
        slices.append(w_kv.shape[0])
    big = np.concatenate(stacked_rows, axis=0)
    u, s, vt = np.linalg.svd(big, full_matrices=False)
    rank = min(kv_compress_dim, s.shape[0])
    total_energy = float(np.sum(s * s))
    kept_energy = float(np.sum(s[:rank] * s[:rank]))
    ratio = kept_energy / total_energy if total_energy > 0.0 else 1.0

    sqrt_s = np.sqrt(np.maximum(s[:rank], 1e-12))
    w_down = np.zeros((kv_compress_dim, big.shape[1]), dtype=np.float32)
    w_down[:rank, :] = sqrt_s[:, None] * vt[:rank, :]

    w_ups: list[np.ndarray] = []
    offset = 0
    for rows in slices:
        w_up = np.zeros((rows, kv_compress_dim), dtype=np.float32)
        w_up[:, :rank] = u[offset : offset + rows, :rank] * sqrt_s[None, :]
        w_ups.append(w_up)
        offset += rows
    return w_down, w_ups, ratio


def _stored_tokens_for_context(
    context_length: int,
    *,
    sink_tokens: int,
    recent_tokens: int | None,
    pool_stride: int,
) -> int:
    if recent_tokens is None or context_length <= sink_tokens + recent_tokens:
        return context_length
    middle = context_length - sink_tokens - recent_tokens
    if pool_stride <= 1:
        return sink_tokens + recent_tokens
    return sink_tokens + (middle // pool_stride) + (middle % pool_stride) + recent_tokens


def run_surgery(
    src: Path,
    dst: Path,
    mode: str = "direct",
    kv_compress_dim: int = 64,
    kv_compress_quant: str = "nf2",
    hadamard: bool = True,
    unit_norm: bool = False,
    kv_share_group_size: int = 1,
    sink_tokens: int = 0,
    recent_tokens: int | None = None,
    pool_stride: int = 1,
    init_mode: str = "svd",
    seed: int = 42,
) -> None:
    if mode not in {"direct", "latent"}:
        raise ValueError("mode must be 'direct' or 'latent'")
    if kv_compress_quant not in _QUANT_CHOICES:
        raise ValueError(f"kv_compress_quant must be one of {_QUANT_CHOICES}")
    if kv_share_group_size <= 0:
        raise ValueError("kv_share_group_size must be positive")
    reader = gguf.GGUFReader(str(src))
    arch = str(reader.fields["general.architecture"].contents())
    writer = gguf.GGUFWriter(str(dst), arch)

    _copy_metadata(reader, writer)
    writer.add_string("nexus.attention.kv_compress_mode", mode)
    writer.add_uint32("nexus.attention.kv_compress_dim", 0 if mode == "direct" else kv_compress_dim)
    writer.add_string("nexus.attention.kv_compress_quant", kv_compress_quant)
    writer.add_bool("nexus.attention.kv_compress_hadamard", hadamard)
    writer.add_bool(
        "nexus.attention.kv_compress_unit_norm", unit_norm if mode == "latent" else False
    )
    writer.add_uint32(
        "nexus.attention.kv_share_group_size", kv_share_group_size if mode == "latent" else 1
    )
    writer.add_uint32("nexus.attention.kv_compress_sink_tokens", sink_tokens)
    if recent_tokens is not None:
        writer.add_uint32("nexus.attention.kv_compress_recent_tokens", recent_tokens)
    writer.add_uint32("nexus.attention.kv_compress_pool_stride", pool_stride)

    tensors_by_name = {t.name: t for t in reader.tensors}
    kv_compress_suffixes = (
        ".self_attn.kv_down_proj.weight",
        ".self_attn.kv_down_proj.bias",
        ".self_attn.kv_compress_norm.weight",
        ".self_attn.kv_up_proj.weight",
        ".self_attn.kv_up_proj.bias",
    )
    replaced = 0
    for t in reader.tensors:
        if t.name.endswith(kv_compress_suffixes):
            replaced += 1
            continue
        writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)

    block_count = int(reader.fields["nexus.block_count"].contents())
    emb_len = int(reader.fields["nexus.embedding_length"].contents())
    kv_heads = int(reader.fields["nexus.attention.head_count_kv"].contents())
    head_dim = int(reader.fields["nexus.attention.head_dimension"].contents())
    kv_dim = kv_heads * head_dim

    added = 0
    svd_energies: list[float] = []
    if mode == "latent":
        rng = np.random.default_rng(seed)
        down_std = 1.0 / np.sqrt(emb_len)
        up_std = 1.0 / np.sqrt(kv_compress_dim)
        for g_start in range(0, block_count, kv_share_group_size):
            g_indices = list(range(g_start, min(g_start + kv_share_group_size, block_count)))
            producer = g_indices[0]
            down_name = f"model.layers.{producer}.self_attn.kv_down_proj.weight"
            norm_name = f"model.layers.{producer}.self_attn.kv_compress_norm.weight"
            can_svd = init_mode == "svd" and all(
                f"model.layers.{idx}.self_attn.k_proj.weight" in tensors_by_name
                and f"model.layers.{idx}.self_attn.v_proj.weight" in tensors_by_name
                for idx in g_indices
            )
            if can_svd:
                pairs = [
                    (
                        _dequantize_matrix(
                            tensors_by_name[f"model.layers.{idx}.self_attn.k_proj.weight"],
                            kv_dim,
                            emb_len,
                        ),
                        _dequantize_matrix(
                            tensors_by_name[f"model.layers.{idx}.self_attn.v_proj.weight"],
                            kv_dim,
                            emb_len,
                        ),
                    )
                    for idx in g_indices
                ]
                w_down_f32, w_ups_f32, energy = svd_group_kv_factorize(pairs, kv_compress_dim)
                svd_energies.append(energy)
                w_down = w_down_f32.astype(np.float16)
                w_ups = [w.astype(np.float16) for w in w_ups_f32]
            else:
                w_down = rng.normal(0.0, down_std, size=(kv_compress_dim, emb_len)).astype(
                    np.float16
                )
                w_ups = [
                    rng.normal(0.0, up_std, size=(2 * kv_dim, kv_compress_dim)).astype(np.float16)
                    for _ in g_indices
                ]

            writer.add_tensor(down_name, w_down, raw_dtype=gguf.GGMLQuantizationType.F16)
            added += 1
            if not unit_norm:
                w_norm = np.ones((kv_compress_dim,), dtype=np.float32)
                writer.add_tensor(norm_name, w_norm, raw_dtype=gguf.GGMLQuantizationType.F32)
                added += 1
            for idx, w_up in zip(g_indices, w_ups, strict=True):
                up_name = f"model.layers.{idx}.self_attn.kv_up_proj.weight"
                writer.add_tensor(up_name, w_up, raw_dtype=gguf.GGMLQuantizationType.F16)
                added += 1
                kb_name = f"model.layers.{idx}.self_attn.k_proj.bias"
                vb_name = f"model.layers.{idx}.self_attn.v_proj.bias"
                if kb_name in tensors_by_name and vb_name in tensors_by_name:
                    b_k = (
                        gguf_dequantize(
                            tensors_by_name[kb_name].data, tensors_by_name[kb_name].tensor_type
                        )
                        .astype(np.float32, copy=False)
                        .reshape(-1)[:kv_dim]
                    )
                    b_v = (
                        gguf_dequantize(
                            tensors_by_name[vb_name].data, tensors_by_name[vb_name].tensor_type
                        )
                        .astype(np.float32, copy=False)
                        .reshape(-1)[:kv_dim]
                    )
                    b_up = np.concatenate([b_k, b_v], axis=0).astype(np.float32)
                    writer.add_tensor(
                        f"model.layers.{idx}.self_attn.kv_up_proj.bias",
                        b_up,
                        raw_dtype=gguf.GGMLQuantizationType.F32,
                    )
                    added += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    orig_b = 2 * kv_heads * head_dim * 2
    if mode == "direct":
        head_b = _compressed_bytes_per_token_per_layer(head_dim, kv_compress_quant, unit_norm=False)
        comp_b = 2 * kv_heads * head_b
        producer_layers = block_count
    else:
        comp_b = _compressed_bytes_per_token_per_layer(
            kv_compress_dim, kv_compress_quant, unit_norm=unit_norm
        )
        producer_layers = (block_count + kv_share_group_size - 1) // kv_share_group_size
    stored_128k = _stored_tokens_for_context(
        131072,
        sink_tokens=sink_tokens,
        recent_tokens=recent_tokens,
        pool_stride=pool_stride,
    )
    kv_128k_mib = (comp_b * producer_layers * stored_128k) / (1024 * 1024)
    orig_128k_mib = (orig_b * block_count * 131072) / (1024 * 1024)
    eff_ratio = orig_128k_mib / kv_128k_mib if kv_128k_mib > 0 else float("inf")
    threads = min(os.cpu_count() or 8, 8)
    print(
        f"Surgery done: {dst} (mode={mode}, replaced={replaced}, +{added} tensors, "
        f"quant={kv_compress_quant}, hadamard={hadamard}, pool_stride={pool_stride})"
    )
    if svd_energies:
        print(
            f"SVD explained energy: avg={100.0 * np.mean(svd_energies):.2f}% "
            f"(min={100.0 * np.min(svd_energies):.2f}%, max={100.0 * np.max(svd_energies):.2f}%)"
        )
    eff_b = comp_b * (producer_layers / block_count)
    print(f"KV/token/layer: {orig_b} B -> {eff_b:.2f} B/layer eff ({orig_b / eff_b:.1f}x spatial)")
    print(
        f"128K context KV: {orig_128k_mib:.1f} MiB -> {kv_128k_mib:.2f} MiB "
        f"({eff_ratio:.1f}x total @ {stored_128k} stored slots)"
    )
    print(
        f"Optimal laptop run command:\n"
        f"  ./model-nexus/nexus-engine/rust/target/release/nexus run --model {dst} --ctx 131072 --threads {threads} --moe-top-k 2 --moe-min-weight 0.35 --chat --user '...'"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Nexus GGUF extreme KV-compression surgery & laptop optimizer"
    )
    parser.add_argument("--src", type=Path, required=True, help="Source GGUF path")
    parser.add_argument("--dst", type=Path, required=True, help="Output surgery GGUF path")
    parser.add_argument(
        "--mode",
        choices=["direct", "latent"],
        default="direct",
        help="direct=TurboQuant Hadamard (zero quality loss), latent=MLA bottleneck (requires QAT-STE)",
    )
    parser.add_argument("--kv-compress-dim", type=int, default=64)
    parser.add_argument("--kv-compress-quant", choices=list(_QUANT_CHOICES), default="nf2")
    parser.add_argument(
        "--no-hadamard", action="store_true", help="Disable Walsh-Hadamard rotation"
    )
    parser.add_argument(
        "--unit-norm",
        action="store_true",
        help="Enable scale-free unit-RMS quantization (latent mode)",
    )
    parser.add_argument(
        "--kv-share-group",
        type=int,
        default=1,
        help="Cross-layer latent KV sharing group size (latent mode)",
    )
    parser.add_argument(
        "--sink-tokens",
        type=int,
        default=4,
        help="Attention sink tokens preserved at full resolution",
    )
    parser.add_argument(
        "--recent-tokens",
        type=int,
        default=1024,
        help="Recent window tokens kept at full resolution",
    )
    parser.add_argument(
        "--pool-stride",
        type=int,
        default=4,
        help="Temporal landmark pooling stride for middle tokens",
    )
    parser.add_argument("--init", choices=["svd", "random"], default="svd")
    args = parser.parse_args()
    run_surgery(
        args.src,
        args.dst,
        mode=args.mode,
        kv_compress_dim=args.kv_compress_dim,
        kv_compress_quant=args.kv_compress_quant,
        hadamard=not args.no_hadamard,
        unit_norm=args.unit_norm,
        kv_share_group_size=args.kv_share_group,
        sink_tokens=args.sink_tokens,
        recent_tokens=args.recent_tokens,
        pool_stride=args.pool_stride,
        init_mode=args.init,
    )


if __name__ == "__main__":
    main()
