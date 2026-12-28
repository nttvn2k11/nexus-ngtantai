r"""
Weight loading: one model plus one file, without touching training state.

This lives in :mod:`model` rather than :mod:`training` because it is a property of a model, not
of a training run: ``nexusForCausalLM.from_pretrained`` needs it, and having the model class
import the training class just to get it would be backwards. It reads the safetensors layout of
nexus-MoE -- the merged expert tensors that a checkpoint on the hub stores -- and writes them
into a live module.

``training.checkpoint`` holds the rest: optimizer state, scheduler state, and step counts, which
a server never needs.

The read plan is derived from the model's own configuration, so it names every parameter the
model actually builds: merged lens projections or compressed KV projections with their norms,
the optional output gate and indexer block, dense feed-forwards and MoE, per-channel residual
scales, and the multi-token prediction heads. A checkpoint whose layout does not match the plan
is reported per key rather than partially loaded.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from model.config import ModelConfig

_F32_SOURCE_EXCEPTION = re.compile(
    r"^(?:model\.norm\.weight|model\.ced_kv_proj\.bias"
    r"|.*\.(?:input_layernorm|post_attention_layernorm)\.weight"
    r"|.*\.self_attn\.(?:q_proj|k_proj|v_proj|ced_kv_proj)\.bias)$"
)


@dataclass(frozen=True)
class HFSafetensorsInspection:
    path: Path
    metadata: dict[str, str]
    source_keys: tuple[str, ...]
    expected_source_keys: tuple[str, ...]
    target_keys: tuple[str, ...]
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]
    shape_mismatches: dict[str, tuple[tuple[int, ...], tuple[int, ...]]]
    source_dtypes: dict[str, str]
    dtype_mismatches: tuple[str, ...]
    file_size: int
    mtime_ns: int

    @property
    def is_compatible(self) -> bool:
        return (
            not self.missing_keys
            and not self.unexpected_keys
            and not self.shape_mismatches
            and not self.dtype_mismatches
        )


@dataclass(frozen=True)
class HFSafetensorsLoadResult:
    path: Path
    metadata: dict[str, str]
    target_device: torch.device
    loaded_target_keys: tuple[str, ...]


def _resolve_hf_safetensors(checkpoint: str | Path) -> Path:
    source = Path(checkpoint)
    if source.is_dir():
        source = source / "model.safetensors"
    if not source.exists():
        raise FileNotFoundError(f"Hugging Face safetensors checkpoint not found: {source}")
    return source


def _open_hf_safetensors(path: Path) -> Any:
    try:
        from safetensors import safe_open
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "safetensors is required for Hugging Face checkpoint loading; install nexus[hf]"
        ) from exc
    return safe_open(path, framework="pt", device="cpu")


_CED_PATCH_FILENAME = "ced_kv_proj.safetensors"
_MTP_PATCH_FILENAME = "mtp_head.safetensors"
_NEXT_PATCH_FILENAME = "next_moe.safetensors"


class _MergedSafetensors:
    r"""
    A merged view of the original checkpoint and the optional patches.

    Each patch holds only the new tensors of one surgery (CED, MTP, Nexus-Next); every other
    tensor stays in the original file. The class presents multiple files as a single checkpoint
    so the rest of the loader does not need to know about the merging. Patch order matters: an
    earlier patch wins if two patches name the same key.
    """

    def __init__(self, base: Any, patches: list[Any]) -> None:
        self._base = base
        self._patches = [patch for patch in patches if patch is not None]
        self._patch_keys = [set(patch.keys()) for patch in self._patches]

    def keys(self) -> list[str]:
        ordered: list[str] = []
        seen: set[str] = set()
        for key in [*self._base.keys(), *(key for patch in self._patches for key in patch.keys())]:
            if key not in seen:
                seen.add(key)
                ordered.append(key)
        return ordered

    def metadata(self) -> dict[str, str] | None:
        return self._base.metadata()

    def get_slice(self, key: str) -> Any:
        for patch, keys in zip(self._patches, self._patch_keys, strict=True):
            if key in keys:
                return patch.get_slice(key)
        return self._base.get_slice(key)

    def get_tensor(self, key: str) -> torch.Tensor:
        for patch, keys in zip(self._patches, self._patch_keys, strict=True):
            if key in keys:
                return patch.get_tensor(key)
        return self._base.get_tensor(key)


@contextmanager
def _open_hf_safetensors_merged(path: Path, config: ModelConfig) -> Iterator[Any]:
    r"""
    Opens the original checkpoint together with every surgery patch available next to it.

    Patches are optional: an unmodified checkpoint opens only the original file and behaves
    exactly as before.
    """

    with ExitStack() as stack:
        base = stack.enter_context(_open_hf_safetensors(path))
        patches: list[Any] = []
        if config.ced.enabled and (path.parent / _CED_PATCH_FILENAME).is_file():
            patches.append(
                stack.enter_context(_open_hf_safetensors(path.parent / _CED_PATCH_FILENAME))
            )
        if config.mtp_num_layers > 0 and (path.parent / _MTP_PATCH_FILENAME).is_file():
            patches.append(
                stack.enter_context(_open_hf_safetensors(path.parent / _MTP_PATCH_FILENAME))
            )
        if (path.parent / _NEXT_PATCH_FILENAME).is_file():
            patches.append(
                stack.enter_context(_open_hf_safetensors(path.parent / _NEXT_PATCH_FILENAME))
            )
        yield _MergedSafetensors(base, patches)


def _target_module_and_name(model: nn.Module, target: str) -> tuple[nn.Module, str]:
    module_path, name = target.rsplit(".", 1)
    return model.get_submodule(module_path), name


def _is_buffer_target(model: nn.Module, target: str) -> bool:
    r"""
    ``target`` names a buffer rather than a parameter or not.

    The router does not need its per-expert aux-loss bias kept in a persistent buffer: the bias
    is shifted by measured load rather than by gradient, so it lives outside the optimizer, but
    a continued run must restart from the same router distribution, so it must survive a
    checkpoint round. A buffer is not a parameter, but the loader assigns parameters, so the two
    must be distinguished -- naming a buffer in the plan without that distinction has caused
    every model with route-bias to fail to load it.
    """

    module, name = _target_module_and_name(model, target)
    return name in module._buffers and name not in module._parameters


def _target_shape(model: nn.Module, target: str) -> tuple[int, ...]:
    module, name = _target_module_and_name(model, target)
    if name in module._parameters:
        parameter = module._parameters[name]
        if parameter is None:
            raise TypeError(f"target is not a model parameter: {target}")
        return tuple(parameter.shape)
    if name in module._buffers:
        buffer = module._buffers[name]
        if buffer is None:
            raise TypeError(f"target is not a model buffer: {target}")
        return tuple(buffer.shape)
    raise TypeError(f"target is neither a model parameter nor a buffer: {target}")


def _assign_model_buffer(model: nn.Module, target: str, value: torch.Tensor) -> None:
    module, name = _target_module_and_name(model, target)
    existing = module._buffers.get(name)
    if not isinstance(existing, torch.Tensor):
        raise TypeError(f"target is not a model buffer: {target}")
    if existing.device.type == "meta":
        module.register_buffer(name, value.detach().clone())
    else:
        with torch.no_grad():
            existing.copy_(value)


def _nexus_moe_load_plan(
    model: nn.Module,
) -> tuple[list[tuple[str, tuple[str, ...]]], ModelConfig]:
    config = getattr(model, "config", None)
    if not isinstance(config, ModelConfig):
        raise TypeError("model must expose a ModelConfig instance")
    plan: list[tuple[str, tuple[str, ...]]] = []
    expected_sources: set[str] = set()

    if any(config.is_ssm_layer(index) for index in range(config.num_layers)):
        raise ValueError(
            "the nexus-MoE converter reads attention-only checkpoints; a stack with "
            "state-space layers has state-space weights with no source, which would be "
            "left at their random initialization. Restore a nexus checkpoint with "
            "training.checkpoint.load_checkpoint instead"
        )

    def add(target: str, *sources: str) -> None:
        plan.append((target, sources))
        expected_sources.update(sources)

    add("embed_tokens.weight", "model.embed_tokens.weight")
    add("norm.weight", "model.norm.weight")
    if not config.tie_embeddings:
        add("lm_head.weight", "lm_head.weight")
    attention_components = ["weight", "bias"] if config.attention_bias else ["weight"]

    def add_layer(prefix: str, target: str, layer_index: int) -> None:
        add(
            f"{target}.attention.input_norm.weight",
            f"{prefix}.input_layernorm.weight",
        )
        if not config.is_ssm_layer(layer_index) and not config.parallel_residual:
            add(
                f"{target}.post_attention_norm.weight",
                f"{prefix}.post_attention_layernorm.weight",
            )
        if config.normalized_residual_stream:
            for target_name, source_name in (
                ("pre_mlp_norm", "pre_feedforward_layernorm"),
                ("post_mlp_norm", "post_feedforward_layernorm"),
            ):
                add(
                    f"{target}.{target_name}.weight",
                    f"{prefix}.{source_name}.weight",
                )
        if config.residual_scale:
            add(
                f"{target}.attention.residual_scale.scale",
                f"{prefix}.attention_residual_scale.scale",
            )
            add(
                f"{target}.ffn_residual_scale.scale",
                f"{prefix}.ffn_residual_scale.scale",
            )
        for component in attention_components:
            if config.latent_kv_enabled:
                add(
                    f"{target}.attention.attention.q_proj.{component}",
                    f"{prefix}.self_attn.q_proj.{component}",
                )
            else:
                add(
                    f"{target}.attention.attention.qkv_proj.{component}",
                    f"{prefix}.self_attn.q_proj.{component}",
                    f"{prefix}.self_attn.k_proj.{component}",
                    f"{prefix}.self_attn.v_proj.{component}",
                )
            add(
                f"{target}.attention.attention.o_proj.{component}",
                f"{prefix}.self_attn.o_proj.{component}",
            )
        if config.latent_kv_enabled:
            for component in attention_components:
                add(
                    f"{target}.attention.attention.kv_a_proj.{component}",
                    f"{prefix}.self_attn.kv_a_proj.{component}",
                )
                add(
                    f"{target}.attention.attention.kv_b_proj.{component}",
                    f"{prefix}.self_attn.kv_b_proj.{component}",
                )
            add(
                f"{target}.attention.attention.q_norm.weight",
                f"{prefix}.self_attn.q_norm.weight",
            )
            add(
                f"{target}.attention.attention.kv_a_norm.weight",
                f"{prefix}.self_attn.kv_a_norm.weight",
            )
        else:
            if config.attention.scoring == "dot_product":
                if config.attention.qk_norm:
                    add(
                        f"{target}.attention.attention.q_norm.weight",
                        f"{prefix}.self_attn.q_norm.weight",
                    )
                    add(
                        f"{target}.attention.attention.k_norm.weight",
                        f"{prefix}.self_attn.k_norm.weight",
                    )
            else:
                if config.attention.key_lens:
                    if config.attention.lens_rank is not None:
                        add(
                            f"{target}.attention.attention.lens_down",
                            f"{prefix}.self_attn.lens_down",
                        )
                        add(
                            f"{target}.attention.attention.lens_up",
                            f"{prefix}.self_attn.lens_up",
                        )
                    else:
                        add(
                            f"{target}.attention.attention.key_lens",
                            f"{prefix}.self_attn.key_lens",
                        )
                if config.attention.lens_gate:
                    add(
                        f"{target}.attention.attention.lens_gate",
                        f"{prefix}.self_attn.lens_gate",
                    )
                add(
                    f"{target}.attention.attention.log_temperature",
                    f"{prefix}.self_attn.log_temperature",
                )
        if config.attention.scoring != "dot_product":
            add(
                f"{target}.attention.attention.recency.rate",
                f"{prefix}.self_attn.recency.rate",
            )
        if config.attention.output_gate:
            for component in ("weight", "bias"):
                add(
                    f"{target}.attention.attention.output_gate.{component}",
                    f"{prefix}.self_attn.output_gate.{component}",
                )
        if (
            config.ced.enabled
            and config.is_ced_kv_layer(layer_index)
            and not config.ced.share_global_kv
        ):
            add(
                f"{target}.attention.attention.ced_kv_proj.weight",
                f"{prefix}.self_attn.ced_kv_proj.weight",
            )
            if config.attention_bias:
                add(
                    f"{target}.attention.attention.ced_kv_proj.bias",
                    f"{prefix}.self_attn.ced_kv_proj.bias",
                )
        if config.ced.enabled and config.ced.value_lens and config.is_ced_kv_layer(layer_index):
            add(
                f"{target}.attention.attention.ced_value_lens",
                f"{prefix}.self_attn.ced_value_lens",
            )
        if config.attention.sparse_enable:
            add(
                f"{target}.attention.attention.block_indexer.query_proj.weight",
                f"{prefix}.self_attn.block_indexer.query_proj.weight",
            )
            add(
                f"{target}.attention.attention.block_indexer.key_proj.weight",
                f"{prefix}.self_attn.block_indexer.key_proj.weight",
            )
        mlp_components = ["weight", "bias"] if config.mlp_bias else ["weight"]
        if config.is_sparse_layer(layer_index):
            add(
                f"{target}.mlp.expert_prototypes",
                f"{prefix}.mlp.expert_prototypes",
            )
            add(
                f"{target}.mlp.expert_gain",
                f"{prefix}.mlp.expert_gain",
            )
            if config.moe.route_bias_enable:
                add(
                    f"{target}.mlp.route_bias",
                    f"{prefix}.mlp.route_bias",
                )
            if config.moe.shared_expert:
                for projection in ("gate_proj", "up_proj", "down_proj"):
                    for component in mlp_components:
                        add(
                            f"{target}.mlp.shared_expert.{projection}.{component}",
                            f"{prefix}.mlp.shared_expert.{projection}.{component}",
                        )
                if config.moe.shared_expert_gate:
                    add(
                        f"{target}.mlp.shared_gate.weight",
                        f"{prefix}.mlp.shared_gate.weight",
                    )
                    add(
                        f"{target}.mlp.shared_gate.bias",
                        f"{prefix}.mlp.shared_gate.bias",
                    )
            for expert_index in range(config.moe.num_experts):
                for projection in ("gate_proj", "up_proj", "down_proj"):
                    for component in mlp_components:
                        add(
                            f"{target}.mlp.experts.{expert_index}.{projection}.{component}",
                            f"{prefix}.mlp.experts.{expert_index}.{projection}.{component}",
                        )
        else:
            for projection in ("gate_proj", "up_proj", "down_proj"):
                for component in mlp_components:
                    add(
                        f"{target}.mlp.{projection}.{component}",
                        f"{prefix}.mlp.{projection}.{component}",
                    )

    for layer_index in range(config.num_layers):
        add_layer(
            f"model.layers.{layer_index}",
            f"transformer.layers.{layer_index}",
            layer_index,
        )
    if config.ced.enabled and config.ced.share_global_kv:
        add("transformer.ced_kv_proj.weight", "model.ced_kv_proj.weight")
        if config.attention_bias:
            add("transformer.ced_kv_proj.bias", "model.ced_kv_proj.bias")
    if config.mtp_num_layers > 0:
        add("mtp_head.final_norm.weight", "model.mtp_head.final_norm.weight")
        for depth in range(config.mtp_num_layers):
            add(
                f"mtp_head.embedding_norm.{depth}.weight",
                f"model.mtp_head.embedding_norm.{depth}.weight",
            )
            add(
                f"mtp_head.hidden_norm.{depth}.weight",
                f"model.mtp_head.hidden_norm.{depth}.weight",
            )
            add(
                f"mtp_head.fusion.{depth}.weight",
                f"model.mtp_head.fusion.{depth}.weight",
            )
            add_layer(
                f"model.mtp_head.layers.{depth}",
                f"mtp_head.layers.{depth}",
                config.num_layers - 1 - depth,
            )
    available_targets = set(model.state_dict())
    planned_targets = {target for target, _ in plan}
    if planned_targets != available_targets:
        missing_targets = planned_targets - available_targets
        extra_targets = available_targets - planned_targets
        details = []
        if missing_targets:
            details.append(f"missing: {', '.join(sorted(missing_targets))}")
        if extra_targets:
            details.append(f"unexpected: {', '.join(sorted(extra_targets))}")
        message = "model does not match the nexus-MoE parameter schema"
        raise ValueError(message + " (" + "; ".join(details) + ")")
    return plan, config


def _nexus_source_shape(
    target_shape: tuple[int, ...],
    source_count: int,
    config: ModelConfig,
) -> tuple[tuple[int, ...], ...]:
    if source_count == 1:
        return (target_shape,)
    query_width = config.num_attention_heads * config.head_dimension
    row_widths = (query_width, config.kv_dimension, config.kv_dimension)
    if len(target_shape) == 1:
        return tuple((width,) for width in row_widths)
    if len(target_shape) != 2 or target_shape[0] != sum(row_widths):
        return tuple((0, 0) for _ in row_widths)
    return tuple((width, target_shape[1]) for width in row_widths)


def inspect_hf_nexus_moe_safetensors(
    model: nn.Module,
    checkpoint: str | Path,
) -> HFSafetensorsInspection:
    path = _resolve_hf_safetensors(checkpoint)
    plan, config = _nexus_moe_load_plan(model)
    state = model.state_dict()
    expected_sources = {source for _, sources in plan for source in sources}
    optional_sources = {
        source for target, sources in plan if _is_buffer_target(model, target) for source in sources
    }
    if config.recency.mode == "none":
        optional_sources.update(
            source
            for target, sources in plan
            if target.endswith(".attention.attention.recency.rate")
            for source in sources
        )
    required_sources = expected_sources - optional_sources
    target_keys = tuple(target for target, _ in plan)
    initial_stat = path.stat()
    with _open_hf_safetensors_merged(path, config) as handle:
        validated_stat = path.stat()
        if (
            validated_stat.st_size != initial_stat.st_size
            or validated_stat.st_mtime_ns != initial_stat.st_mtime_ns
        ):
            raise RuntimeError("checkpoint changed while opening safetensors")
        source_keys = tuple(sorted(handle.keys()))
        raw_metadata = handle.metadata()
        metadata = {
            str(key): str(value)
            for key, value in (raw_metadata if raw_metadata is not None else {}).items()
        }
        source_key_set = set(source_keys)
        if config.tie_embeddings and "lm_head.weight" in source_key_set:
            expected_sources.add("lm_head.weight")
        missing_keys = tuple(sorted(required_sources - source_key_set))
        unexpected_keys = tuple(sorted(source_key_set - expected_sources))
        source_dtypes = {key: str(handle.get_slice(key).get_dtype()) for key in source_keys}
        present_required = required_sources & source_key_set
        counts = Counter(source_dtypes[key] for key in present_required)
        reference_dtype = counts.most_common(1)[0][0] if counts else None
        dtype_mismatches = (
            tuple(
                sorted(
                    key
                    for key in present_required
                    if source_dtypes[key] != reference_dtype
                    and not (
                        reference_dtype == "BF16"
                        and source_dtypes[key] == "F32"
                        and _F32_SOURCE_EXCEPTION.match(key)
                    )
                )
            )
            if reference_dtype is not None
            else ()
        )
        shape_mismatches: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {}
        for target, sources in plan:
            target_shape = tuple(state[target].shape)
            expected_shapes = _nexus_source_shape(target_shape, len(sources), config)
            for source, expected_shape in zip(sources, expected_shapes, strict=True):
                if source not in source_key_set:
                    continue
                actual_shape = tuple(handle.get_slice(source).get_shape())
                if actual_shape != expected_shape:
                    shape_mismatches[source] = (actual_shape, expected_shape)
    return HFSafetensorsInspection(
        path=path,
        metadata=metadata,
        source_keys=source_keys,
        expected_source_keys=tuple(sorted(expected_sources)),
        target_keys=target_keys,
        missing_keys=missing_keys,
        unexpected_keys=unexpected_keys,
        shape_mismatches=shape_mismatches,
        source_dtypes=source_dtypes,
        dtype_mismatches=dtype_mismatches,
        file_size=validated_stat.st_size,
        mtime_ns=validated_stat.st_mtime_ns,
    )


def _assign_model_parameter(
    model: nn.Module,
    target: str,
    value: torch.Tensor,
) -> None:
    module_path, parameter_name = target.rsplit(".", 1)
    module = model.get_submodule(module_path)
    existing = module._parameters.get(parameter_name)
    if not isinstance(existing, nn.Parameter):
        raise TypeError(f"target is not a model parameter: {target}")
    if existing.device.type == "meta":
        module.register_parameter(
            parameter_name,
            nn.Parameter(value.detach(), requires_grad=existing.requires_grad),
        )
    else:
        with torch.no_grad():
            existing.copy_(value)


def load_hf_nexus_moe_safetensors(
    model: nn.Module,
    checkpoint: str | Path,
    *,
    map_location: str | torch.device | None = None,
    strict: bool = True,
) -> HFSafetensorsLoadResult:
    inspection = inspect_hf_nexus_moe_safetensors(model, checkpoint)
    if inspection.shape_mismatches:
        first_key = min(inspection.shape_mismatches)
        actual, expected = inspection.shape_mismatches[first_key]
        raise ValueError(
            f"nexus-MoE shape mismatch for {first_key}: got {actual}, expected {expected}"
        )
    if inspection.dtype_mismatches:
        first_key = inspection.dtype_mismatches[0]
        reference_dtype = next(
            inspection.source_dtypes[key]
            for key in inspection.expected_source_keys
            if key in inspection.source_dtypes
        )
        raise ValueError(
            f"nexus-MoE dtype mismatch for {first_key}: "
            f"{inspection.source_dtypes[first_key]} differs from {reference_dtype}"
        )
    if strict and (inspection.missing_keys or inspection.unexpected_keys):
        raise ValueError(
            "nexus-MoE checkpoint key mismatch: "
            f"{len(inspection.missing_keys)} missing, "
            f"{len(inspection.unexpected_keys)} unexpected"
        )
    parameter = next(model.parameters())
    if parameter.device.type == "meta":
        if not strict and inspection.missing_keys:
            raise ValueError(
                "strict=False cannot leave uninitialized meta parameters for missing tensors"
            )
        target_device = (
            torch.device(map_location) if map_location is not None else torch.device("cpu")
        )
        if target_device.type == "meta":
            target_device = torch.device("cpu")
    else:
        target_device = parameter.device
    plan, config = _nexus_moe_load_plan(model)
    source_key_set = set(inspection.source_keys)
    loaded_targets: list[str] = []
    with _open_hf_safetensors_merged(inspection.path, config) as handle:
        current_stat = inspection.path.stat()
        if (
            current_stat.st_size != inspection.file_size
            or current_stat.st_mtime_ns != inspection.mtime_ns
        ):
            raise RuntimeError("checkpoint changed after preflight validation")
        for target, sources in plan:
            if any(source not in source_key_set for source in sources):
                if config.recency.mode == "none" and target.endswith(
                    ".attention.attention.recency.rate"
                ):
                    module, name = _target_module_and_name(model, target)
                    existing = module._parameters.get(name)
                    if isinstance(existing, nn.Parameter) and existing.device.type == "meta":
                        module.register_parameter(
                            name,
                            nn.Parameter(
                                torch.zeros(
                                    _target_shape(model, target),
                                    dtype=torch.float32,
                                    device=target_device,
                                ),
                                requires_grad=existing.requires_grad,
                            ),
                        )
                continue
            target_shape = _target_shape(model, target)
            if len(sources) == 1:
                value = handle.get_tensor(sources[0]).to(device=target_device)
            else:
                first = handle.get_tensor(sources[0])
                value = torch.empty(target_shape, dtype=first.dtype, device=target_device)
                offset = 0
                for source, expected_shape in zip(
                    sources,
                    _nexus_source_shape(target_shape, len(sources), config),
                    strict=True,
                ):
                    part = handle.get_tensor(source)
                    width = expected_shape[0]
                    value[offset : offset + width].copy_(part)
                    offset += width
            if _is_buffer_target(model, target):
                module, name = _target_module_and_name(model, target)
                buffer = module._buffers[name]
                if buffer is None:
                    raise TypeError(f"target is not a model buffer: {target}")
                _assign_model_buffer(model, target, value.to(dtype=buffer.dtype))
            else:
                _assign_model_parameter(model, target, value)
            loaded_targets.append(target)
    for module in model.modules():
        for name, buffer in tuple(module._buffers.items()):
            if isinstance(buffer, torch.Tensor) and buffer.device.type == "meta":
                module._buffers[name] = torch.zeros(
                    buffer.shape,
                    dtype=buffer.dtype,
                    device=target_device,
                )
    return HFSafetensorsLoadResult(
        path=inspection.path,
        metadata=inspection.metadata,
        target_device=target_device,
        loaded_target_keys=tuple(loaded_targets),
    )


__all__ = [
    "HFSafetensorsInspection",
    "HFSafetensorsLoadResult",
    "inspect_hf_nexus_moe_safetensors",
    "load_hf_nexus_moe_safetensors",
]
