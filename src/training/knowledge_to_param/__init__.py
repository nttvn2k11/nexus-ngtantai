"""Knowledge-to-Parameter mapping for nexus model."""

from __future__ import annotations

from training.knowledge_to_param.common import (
    AlphaEditConfig,
    AlphaEditReport,
    KnowledgeFact,
    NullSpaceStats,
    get_decoder_layers,
    get_layer_down_projs,
    lora_disabled,
    set_lora_enabled,
)
from training.knowledge_to_param.distill import k2p_context_distillation_loss
from training.knowledge_to_param.lora import NullSpaceLoRAProjector
from training.knowledge_to_param.mapper import AlphaEditMapper
from training.knowledge_to_param.projector import (
    alphaedit_closed_form_delta,
    collect_module_covariances,
    compute_nullspace_projector,
)

__all__ = [
    "AlphaEditConfig",
    "AlphaEditMapper",
    "AlphaEditReport",
    "KnowledgeFact",
    "NullSpaceLoRAProjector",
    "NullSpaceStats",
    "alphaedit_closed_form_delta",
    "collect_module_covariances",
    "compute_nullspace_projector",
    "get_decoder_layers",
    "get_layer_down_projs",
    "k2p_context_distillation_loss",
    "lora_disabled",
    "set_lora_enabled",
]
