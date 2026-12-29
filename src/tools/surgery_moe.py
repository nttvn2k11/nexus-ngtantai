r"""Dense -> MoE surgery on safetensors, preserving the expert clone's original bytes."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from model.config import ModelConfig

_SAFETENSORS_DTYPE_MAP: dict[str, tuple[torch.dtype, int]] = {
    "BOOL": (torch.bool, 1),
    "U8": (torch.uint8, 1),
    "I8": (torch.int8, 1),
    "I16": (torch.int16, 2),
    "F16": (torch.float16, 2),
    "BF16": (torch.bfloat16, 2),
    "I32": (torch.int32, 4),
    "F32": (torch.float32, 4),
    "I64": (torch.int64, 8),
    "F64": (torch.float64, 8),
}


@dataclass(frozen=True)
class _Addition:
    key: str
    source_key: str | None
    byte_range: tuple[int, int]
    kind: str = "clone"
    columns: int | None = None
    shape: tuple[int, ...] | None = None


def _moe_layer_indices(config: ModelConfig) -> tuple[int, ...]:
    return tuple(index for index in range(config.num_layers) if config.is_sparse_layer(index))


def _source_header(path: str | Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any], int, int]:
    r"""Reads the safetensors header without loading tensors."""

    with Path(path).open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) < 8:
            raise ValueError(f"truncated safetensors header in {path}")
        header_length = int.from_bytes(prefix, byteorder="little", signed=False)
        header_bytes = handle.read(header_length)
    header = json.loads(header_bytes.decode("utf-8"))
    tensors = {
        str(key): dict(value)
        for key, value in header.items()
        if key != "__metadata__" and isinstance(value, dict)
    }
    return tensors, header, header_length, 8 + header_length


def _strided_columns(
    path: str | Path,
    tensors: Mapping[str, dict[str, Any]],
    source_key: str,
    columns: int,
) -> bytes:
    """Bytes of the first ``columns`` columns (row-major safetensors layout).

    Uses ``safe_open`` so only ``source_key`` is read instead of loading the
    entire safetensors checkpoint into RAM.
    """

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        tensor = handle.get_tensor(source_key)
    return tensor[:, :columns].contiguous().view(torch.uint8).numpy().tobytes()


def _moe_config(source: Mapping[str, Any], **overrides: Any) -> dict[str, Any]:
    target = dict(source)
    moe = dict(target.get("moe", {}))
    moe.update(overrides)
    moe["dense_layers"] = list(moe.get("dense_layers", ()))
    if moe.get("shared_expert_intermediate_size") is not None:
        moe["shared_expert"] = True
    target["moe"] = moe
    return target


def _plan_additions(
    tensors: Mapping[str, dict[str, Any]],
    path: str | Path,
    layer_indices: tuple[int, ...] | list[int],
    *,
    num_experts: int,
    moe_intermediate_size: int | None,
    shared_expert_intermediate_size: int | None,
    route_bias_enable: bool,
) -> tuple[list[_Addition], list[str]]:
    hidden = int(tensors["model.embed_tokens.weight"]["shape"][1])
    additions: list[_Addition] = []
    dropped: list[str] = []

    ced_kv_layers: tuple[int, ...] = ()
    source_attention_bias = False
    config_path = Path(path).parent / "config.json"
    if config_path.is_file():
        try:
            source_config = ModelConfig.from_json(config_path)
            source_attention_bias = source_config.attention_bias
            ced_kv_layers = tuple(
                i for i in range(source_config.num_layers) if source_config.is_ced_kv_layer(i)
            )
        except Exception:
            ced_kv_layers = ()

    for layer in layer_indices:
        prefix = f"model.layers.{layer}.mlp."
        dense_keys = [f"{prefix}{name}_proj.weight" for name in ("gate", "up", "down")]
        for dense_key in dense_keys:
            if dense_key not in tensors:
                raise KeyError(dense_key)
        dropped.extend(dense_keys)
        for expert in range(num_experts):
            for dense_key in dense_keys:
                lo, hi = tensors[dense_key]["data_offsets"]
                additions.append(
                    _Addition(
                        key=dense_key.replace(".mlp.", f".mlp.experts.{expert}."),
                        source_key=dense_key,
                        byte_range=(0, hi - lo),
                    )
                )
        if shared_expert_intermediate_size:
            dense_intermediate = int(tensors[dense_keys[0]]["shape"][0])
            if shared_expert_intermediate_size > dense_intermediate:
                raise ValueError(
                    f"shared_expert_intermediate_size ({shared_expert_intermediate_size}) "
                    f"exceeds source intermediate_size ({dense_intermediate})"
                )
            _, itemsize = _SAFETENSORS_DTYPE_MAP[tensors[dense_keys[0]]["dtype"]]
            for name in ("gate", "up"):
                dense_key = f"{prefix}{name}_proj.weight"
                row_bytes = int(tensors[dense_key]["shape"][1]) * itemsize
                additions.append(
                    _Addition(
                        key=f"{prefix}shared_expert.{name}_proj.weight",
                        source_key=dense_key,
                        byte_range=(0, row_bytes * shared_expert_intermediate_size),
                        kind="strided",
                        columns=shared_expert_intermediate_size,
                    )
                )
            additions.append(
                _Addition(
                    key=f"{prefix}shared_expert.down_proj.weight",
                    source_key=f"{prefix}down_proj.weight",
                    byte_range=(0, hidden * shared_expert_intermediate_size * itemsize),
                    kind="zeros",
                    shape=(hidden, shared_expert_intermediate_size),
                )
            )
        embed_dtype, _ = _SAFETENSORS_DTYPE_MAP[tensors["model.embed_tokens.weight"]["dtype"]]
        additions.append(
            _Addition(
                key=f"{prefix}expert_prototypes",
                source_key=None,
                byte_range=(
                    0,
                    (
                        num_experts * hidden * embed_dtype.itemsize
                        if hasattr(embed_dtype, "itemsize")
                        else num_experts * hidden * 4
                    ),
                ),
                kind="new",
                shape=(num_experts, hidden),
            )
        )
        additions.append(
            _Addition(
                key=f"{prefix}expert_gain",
                source_key=None,
                byte_range=(0, num_experts * 4),
                kind="new",
                shape=(num_experts,),
            )
        )
        if route_bias_enable:
            additions.append(
                _Addition(
                    key=f"{prefix}route_bias",
                    source_key=None,
                    byte_range=(0, num_experts * 4),
                    kind="new",
                    shape=(num_experts,),
                )
            )
    for layer in ced_kv_layers:
        prefix = f"model.layers.{layer}.self_attn."
        source_key = f"{prefix}ced_kv_proj.weight"
        bias_source = f"{prefix}k_proj.bias"
        bias_target = f"{prefix}ced_kv_proj.bias"
        if source_key in tensors:
            lo, hi = tensors[source_key]["data_offsets"]
            additions.append(
                _Addition(
                    key=source_key,
                    source_key=source_key,
                    byte_range=(0, hi - lo),
                    kind="clone",
                )
            )
            if f"{prefix}ced_kv_proj.bias" in tensors:
                lo, hi = tensors[f"{prefix}ced_kv_proj.bias"]["data_offsets"]
                additions.append(
                    _Addition(
                        key=f"{prefix}ced_kv_proj.bias",
                        source_key=f"{prefix}ced_kv_proj.bias",
                        byte_range=(0, hi - lo),
                        kind="clone",
                    )
                )
            elif source_attention_bias and bias_source in tensors:
                lo, hi = tensors[bias_source]["data_offsets"]
                additions.append(
                    _Addition(
                        key=bias_target,
                        source_key=bias_source,
                        byte_range=(0, 2 * (hi - lo)),
                        kind="ced_kv_bias",
                    )
                )
            continue
        source_key = f"{prefix}k_proj.weight"
        if source_key not in tensors:
            continue
        lo, hi = tensors[source_key]["data_offsets"]
        additions.append(
            _Addition(
                key=f"{prefix}ced_kv_proj.weight",
                source_key=source_key,
                byte_range=(0, 2 * (hi - lo)),
                kind="ced_kv",
            )
        )
        if source_attention_bias and bias_source in tensors:
            lo, hi = tensors[bias_source]["data_offsets"]
            additions.append(
                _Addition(
                    key=bias_target,
                    source_key=bias_source,
                    byte_range=(0, 2 * (hi - lo)),
                    kind="ced_kv_bias",
                )
            )
    return additions, dropped


def _write_safetensors(
    src: str | Path,
    target: str | Path,
    dropped: set[str] | list[str] | tuple[str, ...],
    additions: list[_Addition],
) -> None:
    source = load_file(str(src))
    result = {key: value for key, value in source.items() if key not in set(dropped)}
    for addition in additions:
        if addition.kind == "clone" or addition.kind == "ced_kv":
            if addition.kind == "ced_kv":
                prefix = addition.key.rsplit(".ced_kv_proj.weight", 1)[0]
                value = torch.cat(
                    (
                        source[f"{prefix}.k_proj.weight"],
                        source[f"{prefix}.v_proj.weight"],
                    ),
                    dim=0,
                )
            else:
                value = source[addition.source_key or addition.key]
            result[addition.key] = value.contiguous().clone()
        elif addition.kind == "ced_kv_bias":
            prefix = addition.key.rsplit(".ced_kv_proj.bias", 1)[0]
            value = torch.cat(
                (
                    source[f"{prefix}.k_proj.bias"],
                    source[f"{prefix}.v_proj.bias"],
                ),
                dim=0,
            )
            result[addition.key] = value.contiguous().clone()
        elif addition.kind == "strided":
            source_key = addition.source_key
            if source_key is None:
                raise ValueError(f"{addition.key}: strided addition requires a source_key")
            result[addition.key] = source[source_key][: addition.columns, :].contiguous().clone()
        elif addition.kind == "zeros":
            source_key = addition.source_key
            if source_key is None:
                raise ValueError(f"{addition.key}: zeros addition requires a source_key")
            result[addition.key] = torch.zeros(
                addition.shape or tuple(source[source_key].shape),
                dtype=source[source_key].dtype,
            )
        else:
            dtype = (
                torch.float32
                if addition.key.endswith(("route_bias", "expert_gain"))
                else source["model.embed_tokens.weight"].dtype
            )
            result[addition.key] = torch.zeros(addition.shape or (), dtype=dtype)
    save_file(result, str(target))


def _smoke_report(directory: str | Path) -> dict[str, Any]:
    base = Path(directory)
    config = ModelConfig.from_json(base / "config.json")
    state = load_file(str(base / "model.safetensors"))
    layers: list[dict[str, Any]] = []
    for index in _moe_layer_indices(config):
        prefix = f"model.layers.{index}.mlp."
        down_key = f"{prefix}shared_expert.down_proj.weight"
        bias_key = f"{prefix}route_bias"
        layers.append(
            {
                "layer": index,
                "shared_down_proj_zero_at_init": bool(torch.all(state[down_key] == 0)),
                "route_bias_present": bias_key in state,
            }
        )
    return {
        "ok": all(
            item["shared_down_proj_zero_at_init"] and item["route_bias_present"] for item in layers
        ),
        "moe_layers": layers,
    }
