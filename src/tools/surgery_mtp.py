r"""
Attaches a multi-token prediction (MTP) head to an existing nexus checkpoint.

Like :mod:`tools.surgery_ced`, the operation is an *overlay*: the target
directory keeps the original ``model.safetensors`` (and the CED patch if any) and
only adds an ``mtp_head.safetensors`` file with the new head weights.
``model.loading`` patches the sources together on load, so the original
checkpoint is neither copied nor modified.

Each depth ``d`` of the head reuses the final decoder block of the main model
(exactly as :meth:`MultiTokenPredictionHead.load_from_layers`), so the head
starts from a learned representation rather than noise. Norms and fused
projections are initialized with the repo's own initialization, with a fixed
seed so the surgery is repeatable.
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from model.config import ModelConfig
from model.core.model import nexusForCausalLM
from model.loading import _nexus_moe_load_plan
from model.mtp import MultiTokenPredictionHead
from tools.surgery_ced import _link_or_copy

_MTP_PATCH_FILENAME = "mtp_head.safetensors"
_CED_PATCH_FILENAME = "ced_kv_proj.safetensors"
_NEXT_PATCH_FILENAME = "next_moe.safetensors"
_AUX_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "generation_config.json",
)
_INIT_SEED = 20261121


def _target_config(source: ModelConfig, depth: int) -> ModelConfig:
    raw = source.to_dict()
    raw["mtp_num_layers"] = depth
    return ModelConfig.from_dict(raw)


def _build_mtp_patch(
    source_dir: Path,
    target_config: ModelConfig,
) -> dict[str, torch.Tensor]:
    r"""Builds the MTP tensors from the original checkpoint plus a newly initialized head."""
    with torch.device("meta"):
        model = nexusForCausalLM(target_config)
    plan, _ = _nexus_moe_load_plan(model)
    torch.manual_seed(_INIT_SEED)
    head = MultiTokenPredictionHead(target_config)
    head_state = head.state_dict()

    additions: dict[str, torch.Tensor] = {}
    base_path = source_dir / "model.safetensors"
    ced_path = source_dir / _CED_PATCH_FILENAME
    next_path = source_dir / _NEXT_PATCH_FILENAME
    with safe_open(base_path, framework="pt", device="cpu") as base:
        reference_dtype = base.get_slice("model.embed_tokens.weight").get_dtype()
        dtype = {
            "BF16": torch.bfloat16,
            "F16": torch.float16,
            "F32": torch.float32,
        }.get(reference_dtype, torch.bfloat16)
        ced_cm = (
            safe_open(ced_path, framework="pt", device="cpu")
            if ced_path.is_file()
            else nullcontext(None)
        )
        next_cm = (
            safe_open(next_path, framework="pt", device="cpu")
            if next_path.is_file()
            else nullcontext(None)
        )
        with ced_cm as ced, next_cm as next_patch:
            ced_keys = set(ced.keys()) if ced is not None else set()
            next_keys = set(next_patch.keys()) if next_patch is not None else set()
            available_keys = set(base.keys()) | ced_keys | next_keys
            native_by_source = {source: target for target, sources in plan for source in sources}

            def read(key: str, source_key: str) -> torch.Tensor:
                if key in ced_keys:
                    assert ced is not None
                    return ced.get_tensor(key)
                if key in next_keys:
                    assert next_patch is not None
                    return next_patch.get_tensor(key)
                if key in available_keys:
                    return base.get_tensor(key)
                native = native_by_source[source_key]
                return head_state[native[len("mtp_head.") :]]

            for target, sources in plan:
                if not target.startswith("mtp_head."):
                    continue
                if target.startswith("mtp_head.layers."):
                    for source_key in sources:
                        parts = source_key.split(".", 4)
                        if len(parts) != 5 or parts[:3] != ["model", "mtp_head", "layers"]:
                            raise ValueError(f"unexpected MTP layer source: {source_key}")
                        layer_index = target_config.num_layers - 1 - int(parts[3])
                        value = read(f"model.layers.{layer_index}.{parts[4]}", source_key)
                        additions[source_key] = value.detach().to(dtype=dtype).contiguous().clone()
                    continue
                if len(sources) != 1:
                    raise ValueError(f"unexpected MTP load plan entry: {target} -> {sources}")
                patch_key = sources[0]
                local = target[len("mtp_head.") :]
                value = head_state[local]
                additions[patch_key] = value.detach().to(dtype=dtype).contiguous().clone()
    return additions


def inject_mtp_checkpoint(
    source: str | Path,
    target: str | Path,
    *,
    depth: int = 1,
) -> dict[str, Any]:
    r"""Creates an overlay checkpoint with MTP alongside the original checkpoint."""
    source_dir = Path(source)
    target_dir = Path(target)
    if source_dir.expanduser().resolve() == target_dir.expanduser().resolve():
        raise ValueError("target must differ from source; MTP surgery writes an overlay")
    source_config = ModelConfig.from_json(source_dir / "config.json")
    if depth <= 0 or depth >= source_config.num_layers:
        raise ValueError(f"mtp depth must be in [1, {source_config.num_layers - 1}], got {depth}")
    if source_config.mtp_num_layers:
        raise ValueError("source checkpoint already has mtp_num_layers; use it directly")
    target_config = _target_config(source_config, depth)

    additions = _build_mtp_patch(source_dir, target_config)
    if not additions:
        raise ValueError("MTP surgery produced no tensors")

    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "config.json").write_text(
        json.dumps(target_config.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    _link_or_copy(source_dir / "model.safetensors", target_dir / "model.safetensors")
    for patch_name in (_CED_PATCH_FILENAME, _NEXT_PATCH_FILENAME):
        patch_source = source_dir / patch_name
        if patch_source.is_file():
            _link_or_copy(patch_source, target_dir / patch_name)
    for name in _AUX_FILES:
        aux = source_dir / name
        if aux.is_file():
            _link_or_copy(aux, target_dir / name)
    save_file(additions, str(target_dir / _MTP_PATCH_FILENAME))

    manifest = {
        "base": os.path.relpath((source_dir / "model.safetensors").resolve(), target_dir),
        "patches": [
            name
            for name in (_CED_PATCH_FILENAME, _NEXT_PATCH_FILENAME, _MTP_PATCH_FILENAME)
            if (target_dir / name).exists()
        ],
        "mtp": {"enabled": True, "depth": depth, "init_seed": _INIT_SEED},
        "note": "Overlay checkpoint: model.loading merges the base weights with the MTP patch.",
    }
    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "target": str(target_dir),
        "depth": depth,
        "patch_tensors": len(additions),
        "patch_bytes": sum(t.numel() * t.element_size() for t in additions.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Insert MTP prediction heads into a nexus checkpoint as an overlay patch."
    )
    parser.add_argument("source", help="source checkpoint directory")
    parser.add_argument("target", help="target directory for the MTP overlay")
    parser.add_argument("--depth", type=int, default=1, help="number of prediction depths")
    args = parser.parse_args(argv)
    print(json.dumps(inject_mtp_checkpoint(args.source, args.target, depth=args.depth), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
