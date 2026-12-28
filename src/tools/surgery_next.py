r"""
Nexus-Next surgery: sparse MoE with a shared expert.

Check a running nexus-MoE checkpoint that is *dense-equivalent* (every token passes through
every expert) and turn it into a sparse stack:

* ``moe.num_experts_per_tok`` is reduced to ``top_k`` (default 2), so each token runs only
``top_k`` routed experts instead of all of them.
* ``moe.shared_expert`` is enabled: a thick FFN that *every* token passes through. It keeps the
shared language part, while the routed experts handle the specialized parts.
* ``expert_prototypes`` / ``expert_gain`` are re-initialized from the expert weights themselves
(the direction of the ``up_proj`` row with the largest norm). The router prototype of the
original checkpoint is all zeros (uniform softmax), so if left unchanged, ``top_k`` would always
pick the first few experts and the remaining experts would become useless.

The operation is an *overlay*: the original ``model.safetensors`` is not modified, only
``next_moe.safetensors`` and a new ``config.json`` are added. The loading part of
``model.loading`` applies the patch automatically when the file exists (including the
parameter-neutral variant that only has a router override, with no shared expert).

By default it is **parameter-neutral**: it only reduces top-k and re-initializes the router,
adding no parameters. The shared expert is optional (``--shared-expert``) and costs an extra
``3 * hidden * moe_intermediate_size`` per MoE layer -- with nexus-3b-chat that is ~539M
parameters (~15%), pushing the model from 3.6B to 4.2B.

Quality is NOT benchmarked here: the router is initialized from the expert weights, so it
already differs from uniform softmax on the first pass, but one fine-tune is needed for the
routed experts to actually specialize.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from model.config import ModelConfig

_NEXT_PATCH_FILENAME = "next_moe.safetensors"
_CED_PATCH_FILENAME = "ced_kv_proj.safetensors"
_MTP_PATCH_FILENAME = "mtp_head.safetensors"
_AUX_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "generation_config.json",
)
_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def _next_config(
    source: Mapping[str, Any],
    *,
    top_k: int = 2,
    shared_expert: bool = False,
    shared_expert_intermediate_size: int | None = None,
    shared_expert_gate: bool = False,
    shared_expert_gate_init: float = 2.0,
    shared_expert_skip_threshold: float | None = None,
) -> dict[str, Any]:
    r"""Fix the ``moe`` section of a raw config: enable the shared expert with a gate and reduce
    top-k."""

    if shared_expert_gate and not shared_expert:
        raise ValueError("shared_expert_gate requires shared_expert")
    if shared_expert_skip_threshold is not None and not (shared_expert and shared_expert_gate):
        raise ValueError(
            "shared_expert_skip_threshold requires shared_expert and shared_expert_gate"
        )
    target = dict(source)
    moe = dict(target.get("moe", {}))
    moe["num_experts_per_tok"] = top_k
    moe["shared_expert"] = shared_expert
    moe["shared_expert_gate"] = shared_expert_gate
    moe["shared_expert_gate_init"] = shared_expert_gate_init
    if shared_expert_skip_threshold is None:
        moe.pop("shared_expert_skip_threshold", None)
    else:
        moe["shared_expert_skip_threshold"] = shared_expert_skip_threshold
    if shared_expert_intermediate_size is not None:
        moe["shared_expert_intermediate_size"] = shared_expert_intermediate_size
    target["moe"] = moe
    return target


def _sparse_layer_indices(config: ModelConfig) -> list[int]:
    return [index for index in range(config.num_layers) if config.is_sparse_layer(index)]


def _prototype_direction(up_weight: torch.Tensor) -> torch.Tensor:
    r"""
    Router initialization direction from an expert: the ``up_proj`` row with the largest norm.

    The ``up_proj`` row is an input direction that the expert amplifies the most; normalizing it
    gives us a point on the unit sphere for the router prototype to match. If the whole matrix
    is 0 (an untrained checkpoint), there is no data direction to take from and the result is a
    zero vector -- the router then keeps uniform softmax as before.
    """

    norms = up_weight.float().norm(dim=-1)
    index = int(norms.argmax())
    direction = up_weight[index].float()
    norm = float(direction.norm())
    if norm < 1e-6:
        direction = up_weight[0].float()
        norm = float(direction.norm())
    return direction / max(norm, 1e-6)


def _build_next_patch(
    source_dir: Path,
    source_config: ModelConfig,
    target_config: ModelConfig,
) -> dict[str, torch.Tensor]:
    r"""Build the shared expert (average of routed) and the router prototype from the original
    checkpoint."""

    layers = _sparse_layer_indices(source_config)
    if not layers:
        raise ValueError("no sparse layers to upgrade")

    additions: dict[str, torch.Tensor] = {}
    base_path = source_dir / "model.safetensors"
    ced_path = source_dir / _CED_PATCH_FILENAME
    mtp_path = source_dir / _MTP_PATCH_FILENAME
    with safe_open(base_path, framework="pt", device="cpu") as base:
        reference_dtype = base.get_slice("model.embed_tokens.weight").get_dtype()
        dtype = {
            "BF16": torch.bfloat16,
            "F16": torch.float16,
            "F32": torch.float32,
        }.get(reference_dtype, torch.bfloat16)

        extra: dict[str, torch.Tensor] = {}
        for patch_path in (ced_path, mtp_path):
            if patch_path.is_file():
                with safe_open(patch_path, framework="pt", device="cpu") as patch:
                    extra.update({key: patch.get_tensor(key) for key in patch.keys()})

        def read(key: str) -> torch.Tensor:
            if key in extra:
                return extra[key]
            return base.get_tensor(key)

        for layer in layers:
            prefix = f"model.layers.{layer}.mlp."
            if target_config.moe.shared_expert:
                target_width = (
                    target_config.moe.shared_expert_intermediate_size
                    or target_config.moe.moe_intermediate_size
                    or target_config.intermediate_size
                )
                for projection in _PROJECTIONS:
                    members = [
                        read(f"{prefix}experts.{expert}.{projection}.weight").float()
                        for expert in range(source_config.moe.num_experts)
                    ]
                    mean = torch.stack(members).mean(dim=0)
                    if projection in {"gate_proj", "up_proj"} and mean.size(0) != target_width:
                        if target_width < mean.size(0):
                            mean = mean[:target_width, :]
                        else:
                            pad = torch.zeros(
                                (target_width - mean.size(0), mean.size(1)),
                                dtype=mean.dtype,
                            )
                            mean = torch.cat((mean, pad), dim=0)
                    elif projection == "down_proj" and mean.size(1) != target_width:
                        if target_width < mean.size(1):
                            mean = mean[:, :target_width]
                        else:
                            pad = torch.zeros(
                                (mean.size(0), target_width - mean.size(1)),
                                dtype=mean.dtype,
                            )
                            mean = torch.cat((mean, pad), dim=1)
                    additions[f"{prefix}shared_expert.{projection}.weight"] = mean.to(
                        dtype=dtype
                    ).contiguous()
                    if target_config.mlp_bias:
                        bias_members = [
                            read(f"{prefix}experts.{expert}.{projection}.bias").float()
                            for expert in range(source_config.moe.num_experts)
                        ]
                        bias_mean = torch.stack(bias_members).mean(dim=0)
                        if (
                            projection in {"gate_proj", "up_proj"}
                            and bias_mean.size(0) != target_width
                        ):
                            if target_width < bias_mean.size(0):
                                bias_mean = bias_mean[:target_width]
                            else:
                                bias_mean = torch.cat(
                                    (
                                        bias_mean,
                                        torch.zeros(
                                            target_width - bias_mean.size(0),
                                            dtype=bias_mean.dtype,
                                        ),
                                    ),
                                    dim=0,
                                )
                        additions[f"{prefix}shared_expert.{projection}.bias"] = bias_mean.to(
                            dtype=dtype
                        ).contiguous()

            directions = []
            for expert in range(source_config.moe.num_experts):
                up = read(f"{prefix}experts.{expert}.up_proj.weight")
                directions.append(_prototype_direction(up))
            prototypes = torch.stack(directions).to(dtype=dtype)
            additions[f"{prefix}expert_prototypes"] = prototypes.contiguous()
            additions[f"{prefix}expert_gain"] = torch.zeros(
                source_config.moe.num_experts,
                dtype=dtype,
            )
            if target_config.moe.shared_expert_gate:
                additions[f"{prefix}shared_gate.weight"] = torch.zeros(
                    1,
                    source_config.hidden_size,
                    dtype=dtype,
                )
                additions[f"{prefix}shared_gate.bias"] = torch.full(
                    (1,),
                    target_config.moe.shared_expert_gate_init,
                    dtype=dtype,
                )
    return additions


def _link_or_copy(source: Path, target: Path) -> None:
    if source.resolve() == target.resolve():
        raise ValueError(f"refusing to overwrite source file with itself: {source}")
    if target.exists() or target.is_symlink():
        target.unlink()
    try:
        os.symlink(os.path.abspath(source), target)
    except OSError:
        import shutil

        shutil.copy2(source, target)


def inject_next_checkpoint(
    source: str | Path,
    target: str | Path,
    *,
    top_k: int = 2,
    shared_expert: bool = False,
    shared_expert_intermediate_size: int | None = None,
    shared_expert_gate: bool = False,
    shared_expert_gate_init: float = 2.0,
    shared_expert_skip_threshold: float | None = None,
) -> Path:
    """Write the Nexus-Next overlay; returns the patch path."""

    source_dir = Path(source).expanduser().resolve()
    target_dir = Path(target).expanduser().resolve()
    if source_dir == target_dir:
        raise ValueError("target must differ from source; CED/Nexus-Next writes an overlay")
    config_path = source_dir / "config.json"
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    source_config = ModelConfig.from_dict(raw)

    target_raw = _next_config(
        raw,
        top_k=top_k,
        shared_expert=shared_expert,
        shared_expert_intermediate_size=shared_expert_intermediate_size,
        shared_expert_gate=shared_expert_gate,
        shared_expert_gate_init=shared_expert_gate_init,
        shared_expert_skip_threshold=shared_expert_skip_threshold,
    )
    target_config = ModelConfig.from_dict(target_raw)
    additions = _build_next_patch(source_dir, source_config, target_config)
    if not additions:
        raise ValueError("no Nexus-Next tensors produced")

    patch_path = target_dir / _NEXT_PATCH_FILENAME
    target_dir.mkdir(parents=True, exist_ok=True)
    save_file(additions, str(patch_path))

    (target_dir / "config.json").write_text(
        json.dumps(target_raw, indent=2) + "\n",
        encoding="utf-8",
    )
    for name in _AUX_FILES:
        source_file = source_dir / name
        if source_file.is_file():
            _link_or_copy(source_file, target_dir / name)
    model_source = source_dir / "model.safetensors"
    if model_source.is_file():
        _link_or_copy(model_source, target_dir / "model.safetensors")
    for patch_name in (_CED_PATCH_FILENAME, _MTP_PATCH_FILENAME):
        source_patch = source_dir / patch_name
        if source_patch.is_file():
            _link_or_copy(source_patch, target_dir / patch_name)

    manifest = {
        "base": os.path.relpath(source_dir, target_dir),
        "patch": _NEXT_PATCH_FILENAME,
        "next": {
            "top_k": top_k,
            "shared_expert": shared_expert,
            "shared_expert_intermediate_size": shared_expert_intermediate_size,
            "shared_expert_gate": shared_expert_gate,
            "shared_expert_gate_init": shared_expert_gate_init,
            "shared_expert_skip_threshold": shared_expert_skip_threshold,
        },
    }
    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return patch_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Nexus-Next: sparse MoE with shared experts (overlay)"
    )
    parser.add_argument("source", help="original nexus-MoE checkpoint directory")
    parser.add_argument("target", help="overlay directory to write")
    parser.add_argument("--top-k", type=int, default=2, help="routed experts per token")
    parser.add_argument(
        "--shared-expert",
        action="store_true",
        help="add a shared expert (adds ~15%% parameters with nexus-3b)",
    )
    parser.add_argument("--shared-expert-intermediate-size", type=int, default=None)
    parser.add_argument("--shared-expert-gate", action="store_true")
    parser.add_argument("--shared-expert-gate-init", type=float, default=2.0)
    parser.add_argument("--shared-expert-skip-threshold", type=float, default=None)
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k must be >= 1")
    shared_expert = args.shared_expert or args.shared_expert_gate
    patch = inject_next_checkpoint(
        args.source,
        args.target,
        top_k=args.top_k,
        shared_expert=shared_expert,
        shared_expert_intermediate_size=args.shared_expert_intermediate_size,
        shared_expert_gate=args.shared_expert_gate,
        shared_expert_gate_init=args.shared_expert_gate_init,
        shared_expert_skip_threshold=args.shared_expert_skip_threshold,
    )
    print(patch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
