"""Names exported from the model package.

``nexusForCausalLM``
    nexus decoder stack: :class:`LensAttention` (angle scoring, per-head
    read lens, log-distance recency prior) together with prototype-routed
    SwiGLU experts, served via the paged-KV engine. See
    ``docs/architecture_specification.md`` for the design.
"""

from model.attention import (
    AttentionBlock,
    LensAttention,
    MultiHeadLatentAttention,
    PagedAttentionUnsupported,
    PagedKVView,
    build_attention,
)
from model.config import (
    AttentionConfig,
    InferenceConfig,
    ModelConfig,
    MoEConfig,
    RecencyConfig,
    TrainingConfig,
    nexusConfig,
)
from model.core.model import nexusForCausalLM, nexusModel
from model.gating import OutputGate
from model.layers import DecoderLayer, Transformer, TransformerOutput
from model.loading import (
    HFSafetensorsInspection,
    HFSafetensorsLoadResult,
    inspect_hf_nexus_moe_safetensors,
    load_hf_nexus_moe_safetensors,
)
from model.mtp import MultiTokenPredictionHead
from model.multimodal import (
    MODALITIES,
    PLACEHOLDER_TOKENS,
    AudioConfig,
    AudioEncoder,
    ImageConfig,
    ImageEncoder,
    MultimodalConfig,
    MultimodalEncoder,
    VisionBlock,
    build_interleaved_embeds,
    build_media_positions_mask,
    build_multimodal_inputs_embeds,
    placeholder_token,
    placeholder_token_id,
    prepare_images,
    prepare_spectrogram,
)
from model.recency import RecencyPrior
from model.sparse import BlockIndexer, block_sparse_attention
from model.ssm import SelectiveStateSpace, StateSpaceBlock
from model.video import VideoConfig, VideoEncoder, build_inputs_embeds, prepare_frames

__all__ = [
    "MODALITIES",
    "PLACEHOLDER_TOKENS",
    "AttentionBlock",
    "AttentionConfig",
    "AudioConfig",
    "AudioEncoder",
    "BlockIndexer",
    "DecoderLayer",
    "HFSafetensorsInspection",
    "HFSafetensorsLoadResult",
    "ImageConfig",
    "ImageEncoder",
    "InferenceConfig",
    "LensAttention",
    "MoEConfig",
    "ModelConfig",
    "MultiHeadLatentAttention",
    "MultiTokenPredictionHead",
    "MultimodalConfig",
    "MultimodalEncoder",
    "OutputGate",
    "PagedAttentionUnsupported",
    "PagedKVView",
    "RecencyConfig",
    "RecencyPrior",
    "SelectiveStateSpace",
    "StateSpaceBlock",
    "TrainingConfig",
    "Transformer",
    "TransformerOutput",
    "VideoConfig",
    "VideoEncoder",
    "VisionBlock",
    "block_sparse_attention",
    "build_attention",
    "build_inputs_embeds",
    "build_interleaved_embeds",
    "build_media_positions_mask",
    "build_multimodal_inputs_embeds",
    "placeholder_token",
    "placeholder_token_id",
    "prepare_frames",
    "prepare_images",
    "prepare_spectrogram",
    "inspect_hf_nexus_moe_safetensors",
    "load_hf_nexus_moe_safetensors",
    "nexusConfig",
    "nexusForCausalLM",
    "nexusModel",
]
