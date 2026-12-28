r"""
Utilities for injecting CED into an existing nexus checkpoint.

Two pieces are used for this:

* ``_ced_config`` / ``_inject_ced_weights`` work on a plain state dict, suited
to tests and pipelines that already loaded tensors into RAM.
* ``inject_ced_checkpoint`` works directly on a safetensors directory: it keeps
the original checkpoint, writes a patch ``ced_kv_proj.safetensors`` containing
only the new CED tensors, and points ``model.safetensors`` at the original
file. That way a multi-GB checkpoint does not have to be copied just to add
CED; ``model.loading`` patches the files together automatically on load.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from model.config import ModelConfig

_CED_PATCH_FILENAME = "ced_kv_proj.safetensors"
_AUX_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "generation_config.json",
)


def _ced_config(
    source: Mapping[str, Any],
    encoder_layers: int,
    *,
    share_global_kv: bool = False,
) -> dict[str, Any]:
    r"""Writes the ``ced`` section into the config dict, leaving every other key intact."""

    target = dict(source)
    target["ced"] = {
        "enabled": True,
        "encoder_layers": encoder_layers,
        "share_global_kv": share_global_kv,
    }
    return target


def _ced_kv_pair(
    state: Mapping[str, torch.Tensor],
    prefix: str,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    r"""
    Merges a layer's K/V (and bias, if present) into a single CED projection.

    Weights and bias are concatenated in the exact order ``k_proj`` then ``v_proj``
    that ``LensAttention`` uses when splitting ``[kv_dimension, kv_dimension]``.
    Keeping the bias makes the initial affine projection match the original
    projection; without it, a model with ``attention_bias`` loses terms and the
    logits change at the very first step.

    """

    weight = torch.cat((state[f"{prefix}k_proj.weight"], state[f"{prefix}v_proj.weight"]), dim=0)
    bias: torch.Tensor | None = None
    if f"{prefix}k_proj.bias" in state and f"{prefix}v_proj.bias" in state:
        bias = torch.cat((state[f"{prefix}k_proj.bias"], state[f"{prefix}v_proj.bias"]), dim=0)
    return weight, bias


def _inject_ced_weights(
    state: Mapping[str, torch.Tensor],
    kv_layers: tuple[int, ...] | list[int],
    *,
    share_global_kv: bool = False,
    shared_source_layer: int | None = None,
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    r"""
    Folds each global decoder's K/V into a separate CED projection.

    When ``share_global_kv`` is enabled, a single projection is created at
    ``model.ced_kv_proj`` from ``shared_source_layer`` (default: the first global
    layer); the global layers then read through the shared projection. K/V bias
    is carried along when the source has it, so the CED projection keeps the
    original layer's affine map.

    """

    injected = dict(state)
    transplants: list[dict[str, Any]] = []
    if share_global_kv:
        if not kv_layers:
            return injected, transplants
        source_layer = shared_source_layer if shared_source_layer is not None else kv_layers[0]
        prefix = f"model.layers.{source_layer}.self_attn."
        weight, bias = _ced_kv_pair(state, prefix)
        injected["model.ced_kv_proj.weight"] = weight
        record: dict[str, Any] = {
            "layer": source_layer,
            "source": (f"{prefix}k_proj.weight", f"{prefix}v_proj.weight"),
            "target": "model.ced_kv_proj.weight",
        }
        if bias is not None:
            injected["model.ced_kv_proj.bias"] = bias
            record["bias_source"] = (f"{prefix}k_proj.bias", f"{prefix}v_proj.bias")
            record["bias_target"] = "model.ced_kv_proj.bias"
        transplants.append(record)
        return injected, transplants

    for layer in kv_layers:
        prefix = f"model.layers.{layer}.self_attn."
        weight, bias = _ced_kv_pair(state, prefix)
        injected[f"{prefix}ced_kv_proj.weight"] = weight
        record = {
            "layer": layer,
            "source": (f"{prefix}k_proj.weight", f"{prefix}v_proj.weight"),
            "target": f"{prefix}ced_kv_proj.weight",
        }
        if bias is not None:
            injected[f"{prefix}ced_kv_proj.bias"] = bias
            record["bias_source"] = (f"{prefix}k_proj.bias", f"{prefix}v_proj.bias")
            record["bias_target"] = f"{prefix}ced_kv_proj.bias"
        transplants.append(record)
    return injected, transplants


def _link_or_copy(source: Path, target: Path) -> None:
    r"""Creates a relative symlink to ``source``, or copies if symlinks are unsupported."""

    if source.resolve() == target.resolve():
        raise ValueError(f"refusing to overwrite source file with itself: {source}")
    if target.exists() or target.is_symlink():
        target.unlink()
    try:
        target.symlink_to(os.path.relpath(source.resolve(), target.parent))
    except OSError:
        shutil.copy2(source, target)


def _ced_target_config(
    source: ModelConfig,
    encoder_layers: int,
    *,
    share_global_kv: bool,
) -> ModelConfig:
    raw = _ced_config(source.to_dict(), encoder_layers, share_global_kv=share_global_kv)
    return ModelConfig.from_dict(raw)


def _build_ced_patch(
    source_path: Path,
    source_config: ModelConfig,
    target_config: ModelConfig,
    *,
    share_global_kv: bool,
) -> tuple[dict[str, torch.Tensor], list[int]]:
    r"""Reads the original K/V and builds the new CED tensors (without touching the original
    files)."""

    kv_layers = [
        index for index in range(target_config.num_layers) if target_config.is_ced_kv_layer(index)
    ]
    additions: dict[str, torch.Tensor] = {}
    if not kv_layers:
        return additions, kv_layers

    with safe_open(source_path, framework="pt", device="cpu") as handle:
        if share_global_kv:
            prefix = f"model.layers.{kv_layers[0]}.self_attn."
            additions["model.ced_kv_proj.weight"] = torch.cat(
                (
                    handle.get_tensor(f"{prefix}k_proj.weight"),
                    handle.get_tensor(f"{prefix}v_proj.weight"),
                ),
                dim=0,
            )
            if source_config.attention_bias:
                additions["model.ced_kv_proj.bias"] = torch.cat(
                    (
                        handle.get_tensor(f"{prefix}k_proj.bias"),
                        handle.get_tensor(f"{prefix}v_proj.bias"),
                    ),
                    dim=0,
                )
            return additions, kv_layers

        for layer in kv_layers:
            prefix = f"model.layers.{layer}.self_attn."
            additions[f"{prefix}ced_kv_proj.weight"] = torch.cat(
                (
                    handle.get_tensor(f"{prefix}k_proj.weight"),
                    handle.get_tensor(f"{prefix}v_proj.weight"),
                ),
                dim=0,
            )
            if source_config.attention_bias:
                additions[f"{prefix}ced_kv_proj.bias"] = torch.cat(
                    (
                        handle.get_tensor(f"{prefix}k_proj.bias"),
                        handle.get_tensor(f"{prefix}v_proj.bias"),
                    ),
                    dim=0,
                )
    return additions, kv_layers


def inject_ced_checkpoint(
    source: str | Path,
    target: str | Path,
    *,
    encoder_layers: int = 16,
    share_global_kv: bool = False,
) -> dict[str, Any]:
    r"""
    Creates a CED checkpoint as an overlay alongside the original checkpoint.

    The target directory contains a ``config.json`` with CED enabled, a
    ``model.safetensors`` pointing back at the original file, tokenizer files
    symlinked or copied, and a ``ced_kv_proj.safetensors`` with only the new CED
    tensors. ``model.loading`` patches the original with the patch automatically.

    """

    source_dir = Path(source)
    target_dir = Path(target)
    if source_dir.expanduser().resolve() == target_dir.expanduser().resolve():
        raise ValueError("target must differ from source; CED surgery writes an overlay")
    source_config = ModelConfig.from_json(source_dir / "config.json")
    if not 1 <= encoder_layers < source_config.num_layers:
        raise ValueError(
            f"encoder_layers must be in [1, {source_config.num_layers - 1}], got {encoder_layers}"
        )
    target_config = _ced_target_config(
        source_config,
        encoder_layers,
        share_global_kv=share_global_kv,
    )

    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "config.json").write_text(
        json.dumps(target_config.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    _link_or_copy(source_dir / "model.safetensors", target_dir / "model.safetensors")
    for name in _AUX_FILES:
        source_file = source_dir / name
        if source_file.is_file():
            _link_or_copy(source_file, target_dir / name)

    additions, kv_layers = _build_ced_patch(
        source_dir / "model.safetensors",
        source_config,
        target_config,
        share_global_kv=share_global_kv,
    )
    if additions:
        save_file(additions, str(target_dir / _CED_PATCH_FILENAME))

    manifest = {
        "base": os.path.relpath(source_dir.resolve(), target_dir),
        "patch": _CED_PATCH_FILENAME,
        "ced": {
            "enabled": True,
            "encoder_layers": encoder_layers,
            "share_global_kv": share_global_kv,
        },
        "note": (
            "Overlay checkpoint: model.loading merges model.safetensors with the "
            "CED patch; the base checkpoint is not modified."
        ),
    }
    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "target": str(target_dir),
        "base": os.path.relpath(source_dir.resolve(), target_dir),
        "encoder_layers": encoder_layers,
        "share_global_kv": share_global_kv,
        "kv_layers": kv_layers,
        "patch_tensors": sorted(additions),
        "patch_bytes": sum(tensor.numel() * tensor.element_size() for tensor in additions.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Insert CED into a nexus safetensors checkpoint as an overlay patch."
    )
    parser.add_argument("source", help="source checkpoint directory")
    parser.add_argument("target", help="target directory for the CED overlay")
    parser.add_argument(
        "--encoder-layers",
        type=int,
        default=16,
        help="number of leading causal-encoder layers (default: 16)",
    )
    parser.add_argument(
        "--share-global-kv",
        action="store_true",
        help="use one shared CED projection instead of one per global layer",
    )
    args = parser.parse_args(argv)
    summary = inject_ced_checkpoint(
        args.source,
        args.target,
        encoder_layers=args.encoder_layers,
        share_global_kv=args.share_global_kv,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
