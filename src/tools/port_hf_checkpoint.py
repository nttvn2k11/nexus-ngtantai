r"""
Converts a Llama/Cohere/Gemma-style HF checkpoint to the nexus format.

An external checkpoint cannot be loaded directly into nexus: nexus keeps Q/K/V
in a fused GEMM, uses different module names, and by default has its own
mechanisms (reading lens, learned temperature, prior recency, residual gain).
This tool builds a ``ModelConfig`` in a **compatible profile** -- plain dot
products, key lens off, no residual gain -- then:

1. builds the model on ``meta`` to know exactly the tensor schema the loader
   expects;
2. compares the source checkpoint against that schema and reports every
   missing/extra/wrong-shape key;
3. writes to the target directory in the **layout that
   ``nexusForCausalLM.from_checkpoint`` reads** (Q/K/V split, ``model.layers.*``
   names) with the same nexus ``config.json``.

Unlike a hard rename table, the numerical formatting flags
(``norm_offset``, ``scaled_embeddings``, ``normalized_residual_stream``,
``rope_local_theta``...) are derived from the source architecture/tensors
themselves. These are flags that leave no trace in the tensor list: a missing
one still loads all weights and the forward pass still runs, only the math is
wrong.

Usage (from the repository root)::

    python -m tools.port_hf_checkpoint --source CohereLabs/tiny-aya-base --output
    checkpoints/tiny-aya

``--source`` takes a local directory **or** a Hugging Face repo id. The repo id
is downloaded to the hub cache first, and a gated repo needs an accepted license
and a token (``huggingface-cli login``).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, cast

import torch
from safetensors.torch import load_file, save_file

from model.config import AttentionConfig, ModelConfig, MoEConfig, RecencyConfig
from model.core.model import nexusForCausalLM
from model.loading import inspect_hf_nexus_moe_safetensors

_IGNORED_SUFFIXES = (
    "rotary_emb.inv_freq",
    "rotary_emb.cos_cached",
    "rotary_emb.sin_cached",
)

_REPO_FILE_PATTERNS = (
    "config.json",
    "*.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)

_SOFCAPPING_KEYS = ("attn_logit_softcapping", "final_logit_softcapping")

_ACTIVATIONS = {
    "silu": "silu",
    "swish": "silu",
    "gelu": "gelu",
    "relu": "relu",
    "gelu_pytorch_tanh": "gelu_pytorch_tanh",
    "gelu_tanh": "gelu_pytorch_tanh",
}


def _looks_like_repo_id(value: str) -> bool:
    r"""``owner/name`` is a repo id when it is not a local path."""

    if value.startswith((".", "/", "~")):
        return False
    parts = value.split("/")
    return len(parts) == 2 and all(parts)


def _download_repo(repo_id: str, revision: str | None = None) -> Path:
    r"""Downloads the checkpoint from the hub to the cache, only the files needed for conversion."""

    try:
        from huggingface_hub import snapshot_download
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError(
            "reading a repo id needs huggingface_hub; pass a local directory or "
            "pip install huggingface_hub"
        ) from exc
    try:
        return Path(
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                allow_patterns=list(_REPO_FILE_PATTERNS),
            )
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"could not download {repo_id!r}: {exc}. A gated repo needs an accepted "
            "license and a token (huggingface-cli login)."
        ) from exc


def _resolve_source(source: str | Path, revision: str | None = None) -> Path:
    r"""A local path that exists, or a repo id downloaded before conversion."""

    path = Path(source)
    if path.is_dir():
        return path
    if isinstance(source, str) and _looks_like_repo_id(source):
        return _download_repo(source, revision)
    raise FileNotFoundError(f"source is neither a directory nor a repo id: {source}")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path} is not a JSON object")
    return value


def _is_gemma(hf: dict[str, Any]) -> bool:
    r"""Recognizes the Gemma family from the architecture, not from weight values."""

    architectures = hf.get("architectures") or []
    if any("gemma" in str(item).lower() for item in architectures):
        return True
    if str(hf.get("model_type", "")).lower().startswith("gemma"):
        return True
    return "hidden_activation" in hf or "rope_local_base_freq" in hf


def _source_activation(hf: dict[str, Any]) -> str:
    r"""Reads the activation from the source's own key: Gemma uses ``hidden_activation``."""

    raw = hf.get("hidden_activation", hf.get("hidden_act", "silu"))
    activation = _ACTIVATIONS.get(str(raw).lower())
    if activation is None:
        raise ValueError(f"unsupported activation: {raw}")
    return activation


def _pattern_from_layer_types(
    layer_types: list[str],
    *,
    full_position: str = "none",
) -> tuple[str, str]:
    r"""
    Builds the window/position pattern pair from the source checkpoint's
    ``layer_types``.

    Defaults to the Cohere2 assumption (full layers are NoPE). Gemma needs
    ``full_position="rope"``: its global layers still rotate positions, so
    keeping the other assumption would turn RoPE off on every full layer.

    """

    windows: list[str] = []
    positions: list[str] = []
    for entry in layer_types:
        if entry in {"sliding_attention", "sliding_window"}:
            windows.append("local")
            positions.append("rope")
        elif entry in {"full_attention", "full"}:
            windows.append("full")
            positions.append(full_position)
        else:
            raise ValueError(f"unsupported layer type: {entry}")
    position_pattern = ",".join(positions)
    if positions and len(set(positions)) == 1:
        position_pattern = positions[0]
    return ",".join(windows), position_pattern


def _gemma_window_pattern(layers: int, sliding_window_pattern: object) -> tuple[str, str]:
    r"""
    Gemma's window cycle: ``is_sliding = (idx + 1) % pattern != 0``.

    Global layers sit at the end of each cycle (pattern-1, 2*pattern-1, ...), not
    at the first layer; shifting the cycle by one position changes the window of
    the whole stack.

    """

    try:
        pattern = int(cast(Any, sliding_window_pattern))
    except (TypeError, ValueError) as exc:
        raise ValueError("sliding_window_pattern must be a positive integer") from exc
    if pattern <= 0:
        return "", "rope"
    windows = ["full" if (index + 1) % pattern == 0 else "local" for index in range(layers)]
    return ",".join(windows), "rope"


def _source_tensors(source: Path) -> dict[str, torch.Tensor]:
    """Read every safetensors shard of the source checkpoint."""

    files = sorted(source.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors file under {source}")
    tensors: dict[str, torch.Tensor] = {}
    for path in files:
        tensors.update(load_file(str(path)))
    return tensors


def build_config(
    hf: dict[str, Any],
    *,
    window_pattern: str | None = None,
    position_pattern: str | None = None,
    qk_norm: bool = False,
    parallel_residual: bool | None = None,
    norm_offset: bool | None = None,
    normalized_residual_stream: bool | None = None,
    scaled_embeddings: bool | None = None,
) -> ModelConfig:
    r"""
    Builds a ``ModelConfig`` in a compatible profile from the source checkpoint's config.

    Architecture flags are derived from the source; only explicit caller
    choices override them. ``normalized_residual_stream`` is off by default
    here and is only enabled in :func:`convert` when the checkpoint actually
    carries two feed-forward norms -- Gemma's own config has no key for it.

    """

    for key in _SOFCAPPING_KEYS:
        if hf.get(key) is not None:
            raise ValueError(
                f"nexus cannot represent {key}: porting this checkpoint would silently "
                "change the attention logits"
            )

    layers = int(hf["num_hidden_layers"])
    gemma = _is_gemma(hf)
    model_type = str(hf.get("model_type", "")).lower()
    architectures = " ".join(str(a).lower() for a in hf.get("architectures", ()))
    cohere2 = (
        "cohere" in model_type
        or "cohere" in architectures
        or ("layer_norm_eps" in hf and "rms_norm_eps" not in hf and not gemma)
    )
    layer_types = hf.get("layer_types")
    sliding_window = None if hf.get("use_sliding_window") is False else hf.get("sliding_window")
    if layer_types is not None:
        if not isinstance(layer_types, list) or len(layer_types) != layers:
            raise ValueError("layer_types must be a list with one entry per layer")
        derived_window, derived_position = _pattern_from_layer_types(
            layer_types,
            full_position="none" if cohere2 else "rope",
        )
    elif gemma and sliding_window is not None and hf.get("sliding_window_pattern"):
        derived_window, derived_position = _gemma_window_pattern(
            layers,
            hf["sliding_window_pattern"],
        )
    elif sliding_window is not None and cohere2:
        derived_window, derived_position = "local,local,local,full", "rope,rope,rope,none"
    elif sliding_window is not None:
        derived_window, derived_position = "local", "rope"
    else:
        derived_window, derived_position = "", "rope"
    window = window_pattern or derived_window
    position = position_pattern or derived_position
    if "local" in window.split(",") and sliding_window is None:
        raise ValueError(
            "the source config has no sliding_window but the pattern names a local layer"
        )

    heads = int(hf["num_attention_heads"])
    if gemma and "head_dim" not in hf:
        raise ValueError("gemma checkpoints must state head_dim explicitly")
    head_dim = int(hf["head_dim"]) if "head_dim" in hf else int(hf["hidden_size"]) // heads

    rope_parameters = hf.get("rope_parameters")
    if isinstance(rope_parameters, dict):
        raw_theta = rope_parameters.get("rope_theta")
        if raw_theta is None:
            for sub in ("full_attention", "sliding_attention"):
                nested = rope_parameters.get(sub)
                if isinstance(nested, dict) and nested.get("rope_theta") is not None:
                    raw_theta = nested["rope_theta"]
                    break
        rope_theta = float(raw_theta if raw_theta is not None else hf.get("rope_theta", 10_000.0))
    else:
        rope_theta = float(hf.get("rope_theta", 10_000.0))
    rope_local_base = hf.get("rope_local_base_freq")
    rope_local_theta = float(rope_local_base) if rope_local_base is not None else None

    if "rms_norm_eps" in hf:
        norm_style, norm_eps = "plain", float(hf["rms_norm_eps"])
    elif "layer_norm_eps" in hf:
        norm_style, norm_eps = "layer", float(hf["layer_norm_eps"])
    else:
        norm_style, norm_eps = "plain", 1e-6
    activation = _source_activation(hf)

    if norm_offset is None:
        norm_offset = gemma
    if scaled_embeddings is None:
        scaled_embeddings = gemma
    if normalized_residual_stream is None:
        normalized_residual_stream = False
    if parallel_residual is None:
        parallel_residual = bool(hf.get("parallel_residual", True))

    return ModelConfig(
        vocab_size=int(hf["vocab_size"]),
        hidden_size=int(hf["hidden_size"]),
        num_layers=layers,
        num_attention_heads=heads,
        shared_kv_heads=int(hf.get("num_key_value_heads", heads)),
        head_dimension=head_dim,
        intermediate_size=int(hf["intermediate_size"]),
        max_context_length=int(
            hf.get("max_position_embeddings", hf.get("max_sequence_length", 8192))
        ),
        rms_norm_eps=norm_eps,
        tie_embeddings=bool(hf.get("tie_word_embeddings", True)),
        attention_bias=bool(hf.get("attention_bias", False)),
        mlp_bias=bool(hf.get("mlp_bias", False)),
        activation=activation,
        parallel_residual=parallel_residual,
        norm_style=norm_style,
        norm_offset=norm_offset,
        normalized_residual_stream=normalized_residual_stream,
        scaled_embeddings=scaled_embeddings,
        residual_scale=False,
        logit_scale=float(hf.get("logit_scale", 1.0)),
        recency=RecencyConfig(mode="none"),
        attention=AttentionConfig(
            scoring="dot_product",
            qk_norm=qk_norm,
            key_lens=False,
            attention_type="softmax",
            sliding_window=int(sliding_window) if sliding_window is not None else None,
            layer_window_pattern=window,
            layer_position_pattern=position,
            rope_theta=rope_theta,
            rope_local_theta=rope_local_theta,
        ),
        moe=MoEConfig(dense_layers=tuple(range(layers))),
    )


def _split_fused_qkv(
    tensors: dict[str, torch.Tensor],
    config: ModelConfig,
) -> dict[str, torch.Tensor]:
    r"""Splits a fused ``qkv_proj`` into the three tensors the loader expects."""

    query_width = config.num_attention_heads * config.head_dimension
    kv_width = config.shared_kv_heads * config.head_dimension
    for layer_index in range(config.num_layers):
        prefix = f"model.layers.{layer_index}"
        fused_name = f"{prefix}.self_attn.qkv_proj.weight"
        if fused_name in tensors:
            query, key, value = tensors[fused_name].split([query_width, kv_width, kv_width], dim=0)
            tensors[f"{prefix}.self_attn.q_proj.weight"] = query
            tensors[f"{prefix}.self_attn.k_proj.weight"] = key
            tensors[f"{prefix}.self_attn.v_proj.weight"] = value
            del tensors[fused_name]
        fused_bias = f"{prefix}.self_attn.qkv_proj.bias"
        if fused_bias in tensors:
            q_bias, k_bias, v_bias = tensors[fused_bias].split(
                [query_width, kv_width, kv_width], dim=0
            )
            tensors[f"{prefix}.self_attn.q_proj.bias"] = q_bias
            tensors[f"{prefix}.self_attn.k_proj.bias"] = k_bias
            tensors[f"{prefix}.self_attn.v_proj.bias"] = v_bias
            del tensors[fused_bias]
    return tensors


def convert(
    source: str | Path,
    output: Path,
    *,
    window_pattern: str | None = None,
    position_pattern: str | None = None,
    overwrite: bool = False,
    dtype: str = "bfloat16",
    revision: str | None = None,
    norm_offset: bool | None = None,
    normalized_residual_stream: bool | None = None,
    scaled_embeddings: bool | None = None,
) -> ModelConfig:
    r"""Converts the checkpoint and re-verifies it with nexus's own reader."""

    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"{output} already has files; pass --overwrite to replace them")
    source = _resolve_source(source, revision)
    tensors = _source_tensors(source)
    has_qk_norm = any(name.endswith("self_attn.q_norm.weight") for name in tensors)
    has_ffn_norms = all(
        f"model.layers.0.{name}" in tensors
        for name in (
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        )
    )
    has_post_attention_norm = "model.layers.0.post_attention_layernorm.weight" in tensors
    config = build_config(
        _read_json(source / "config.json"),
        window_pattern=window_pattern,
        position_pattern=position_pattern,
        qk_norm=has_qk_norm,
        parallel_residual=not has_post_attention_norm,
        norm_offset=norm_offset,
        normalized_residual_stream=(
            has_ffn_norms if normalized_residual_stream is None else normalized_residual_stream
        ),
        scaled_embeddings=scaled_embeddings,
    )
    with torch.device("meta"):
        model = nexusForCausalLM(config)

    tensors = _split_fused_qkv(tensors, config)
    keep = {name for name in tensors if not name.endswith(_IGNORED_SUFFIXES)}
    if config.tie_embeddings:
        keep.discard("lm_head.weight")
    conversion_dtype = getattr(torch, dtype)
    payload = {
        name: tensor.to(conversion_dtype) for name, tensor in tensors.items() if name in keep
    }

    output.mkdir(parents=True, exist_ok=True)
    save_file(payload, str(output / "model.safetensors"))
    (output / "config.json").write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        candidate = source / name
        if candidate.is_file():
            shutil.copy2(candidate, output / name)
    inspection = inspect_hf_nexus_moe_safetensors(model, output)
    problems = []
    if inspection.missing_keys:
        problems.append(f"missing: {', '.join(inspection.missing_keys)}")
    if inspection.unexpected_keys:
        problems.append(f"unexpected: {', '.join(inspection.unexpected_keys)}")
    if inspection.shape_mismatches:
        problems.append(
            "shape: "
            + ", ".join(
                f"{name} {actual} != {expected}"
                for name, (actual, expected) in sorted(inspection.shape_mismatches.items())
            )
        )
    if problems:
        raise ValueError(
            "checkpoint does not match the nexus profile (" + "; ".join(problems) + ")"
        )
    print(f"wrote {len(payload)} tensors to {output}")
    return config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        required=True,
        help="HF checkpoint directory, or a repo id such as CohereLabs/tiny-aya-base",
    )
    parser.add_argument("--output", required=True, type=Path, help="nexus directory to write")
    parser.add_argument("--window-pattern", default=None, help="override layer_window_pattern")
    parser.add_argument("--position-pattern", default=None, help="override layer_position_pattern")
    parser.add_argument("--revision", default=None, help="repo id revision (default: main)")
    parser.add_argument("--dtype", default="bfloat16", help="dtype of tensors to write")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    config = convert(
        args.source,
        args.output,
        window_pattern=args.window_pattern,
        position_pattern=args.position_pattern,
        overwrite=args.overwrite,
        dtype=args.dtype,
        revision=args.revision,
    )
    print(f"params: {config.num_parameters:,}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
