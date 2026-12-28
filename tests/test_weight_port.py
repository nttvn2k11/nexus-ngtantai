r"""
Load an HF checkpoint's weights into nexus via a compatible profile.

That profile is a set of flags turning off every mechanism an external checkpoint has no
parameters for:
scoring via dot product with q_norm/k_norm, RMSNorm without centering, no residual scaling, no
recency
prior. In that profile the tensor mapping is one-to-one, so an export -> convert -> load round
trip must
return the original logits.

"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import tools.port_hf_checkpoint as port_tool
from model.config import AttentionConfig, ModelConfig, MoEConfig, RecencyConfig
from model.core.model import nexusForCausalLM
from tools.port_hf_checkpoint import convert

_HF_CONFIG = {
    "vocab_size": 64,
    "hidden_size": 16,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 8,
    "intermediate_size": 32,
    "max_position_embeddings": 16,
    "layer_norm_eps": 1e-6,
    "tie_word_embeddings": True,
    "sliding_window": 4,
    "rope_parameters": {"rope_theta": 10000.0},
    "logit_scale": 0.0625,
    "layer_types": ["sliding_attention", "full_attention"],
}


_LLAMA_HF_CONFIG = {
    "vocab_size": 64,
    "hidden_size": 16,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 8,
    "intermediate_size": 32,
    "max_position_embeddings": 16,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": True,
    "rope_theta": 10000.0,
    "hidden_act": "silu",
}


def _profile_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=2,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=16,
        parallel_residual=True,
        norm_style="layer",
        residual_scale=False,
        logit_scale=0.0625,
        recency=RecencyConfig(mode="none"),
        attention=AttentionConfig(
            scoring="dot_product",
            qk_norm=True,
            key_lens=False,
            sliding_window=4,
            layer_window_pattern="local,full",
            layer_position_pattern="rope,none",
        ),
        moe=MoEConfig(dense_layers=(0, 1)),
    )


def _export_hf(model: nexusForCausalLM, *, fused_qkv: bool) -> dict[str, torch.Tensor]:
    r"""Write the nexus state dict under the names an HF checkpoint uses."""

    config = model.config
    state = model.state_dict()
    exported = {
        "model.embed_tokens.weight": state["embed_tokens.weight"],
        "model.norm.weight": state["norm.weight"],
    }
    query_width = config.num_attention_heads * config.head_dimension
    kv_width = config.shared_kv_heads * config.head_dimension
    for index in range(config.num_layers):
        source = f"transformer.layers.{index}"
        target = f"model.layers.{index}"
        exported[f"{target}.input_layernorm.weight"] = state[
            f"{source}.attention.input_norm.weight"
        ]
        post_norm = f"{source}.post_attention_norm.weight"
        if post_norm in state:
            exported[f"{target}.post_attention_layernorm.weight"] = state[post_norm]
        attention_prefix = f"{source}.attention.attention"
        if fused_qkv:
            exported[f"{target}.self_attn.qkv_proj.weight"] = state[
                f"{attention_prefix}.qkv_proj.weight"
            ]
        else:
            query, key, value = state[f"{attention_prefix}.qkv_proj.weight"].split(
                [query_width, kv_width, kv_width], dim=0
            )
            exported[f"{target}.self_attn.q_proj.weight"] = query
            exported[f"{target}.self_attn.k_proj.weight"] = key
            exported[f"{target}.self_attn.v_proj.weight"] = value
        exported[f"{target}.self_attn.o_proj.weight"] = state[f"{attention_prefix}.o_proj.weight"]
        q_norm = f"{attention_prefix}.q_norm.weight"
        if q_norm in state:
            exported[f"{target}.self_attn.q_norm.weight"] = state[q_norm]
            exported[f"{target}.self_attn.k_norm.weight"] = state[
                f"{attention_prefix}.k_norm.weight"
            ]
        for projection in ("gate_proj", "up_proj", "down_proj"):
            exported[f"{target}.mlp.{projection}.weight"] = state[
                f"{source}.mlp.{projection}.weight"
            ]
    return exported


def _write_source(
    directory: Path,
    tensors: dict[str, torch.Tensor],
    config: dict[str, object] | None = None,
) -> Path:
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(
        json.dumps(config if config is not None else _HF_CONFIG), encoding="utf-8"
    )
    save_file(tensors, str(directory / "model.safetensors"))
    return directory


def test_the_compatibility_profile_has_no_nexus_only_tensors() -> None:
    with torch.device("meta"):
        model = nexusForCausalLM(_profile_config())
    keys = set(model.state_dict())
    assert not any(
        name.endswith(("log_temperature", "recency.rate", "residual_scale.scale")) for name in keys
    )
    assert any(name.endswith("attention.attention.q_norm.weight") for name in keys)
    assert sum(p.numel() for p in model.parameters()) == model.config.num_parameters


def test_dot_product_requires_a_position_free_recency_and_no_lens() -> None:
    with pytest.raises(ValueError, match="requires key_lens false"):
        AttentionConfig(scoring="dot_product", key_lens=True)
    with pytest.raises(ValueError, match="qk_norm requires scoring 'dot_product'"):
        AttentionConfig(qk_norm=True)
    with pytest.raises(ValueError, match="recency prior"):
        ModelConfig(
            vocab_size=64,
            hidden_size=16,
            num_layers=1,
            num_attention_heads=2,
            shared_kv_heads=1,
            head_dimension=8,
            intermediate_size=32,
            max_context_length=16,
            attention=AttentionConfig(scoring="dot_product", key_lens=False),
        )


def test_a_hf_checkpoint_round_trips_through_the_converter(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = nexusForCausalLM(_profile_config()).eval()
    source = _write_source(tmp_path / "hf", _export_hf(model, fused_qkv=False))
    output = tmp_path / "nexus"

    converted = convert(source, output, dtype="float32")
    restored = nexusForCausalLM.from_checkpoint(output).eval()

    assert converted.to_dict() == model.config.to_dict()
    ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        assert torch.equal(model(ids).logits, restored(ids).logits)


def test_the_converter_splits_a_fused_qkv_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(1)
    model = nexusForCausalLM(_profile_config()).eval()
    source = _write_source(tmp_path / "hf", _export_hf(model, fused_qkv=True))
    output = tmp_path / "nexus"

    convert(source, output, dtype="float32")
    restored = nexusForCausalLM.from_checkpoint(output).eval()

    ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        assert torch.equal(model(ids).logits, restored(ids).logits)


def test_logit_scale_multiplies_the_output() -> None:
    torch.manual_seed(5)
    base = nexusForCausalLM(replace(_profile_config(), logit_scale=1.0)).eval()
    scaled = nexusForCausalLM(_profile_config()).eval()
    scaled.load_state_dict(base.state_dict())
    ids = torch.randint(0, 64, (1, 6))
    with torch.no_grad():
        assert torch.allclose(scaled(ids).logits, base(ids).logits * 0.0625, atol=1e-6)


def test_the_tiny_aya_config_matches_the_hub_parameter_count() -> None:
    r"""The total parameter count must equal exactly the safetensors number on the hub."""

    config = ModelConfig.from_json(Path(__file__).parents[1] / "nexus" / "config_tiny_aya.json")
    assert config.num_parameters == 3_349_227_520
    assert config.attention.scoring == "dot_product"
    assert config.attention.qk_norm is False
    assert config.norm_style == "layer"
    assert config.logit_scale == 0.0625
    with torch.device("meta"):
        model = nexusForCausalLM(config)
    assert sum(p.numel() for p in model.parameters()) == 3_349_227_520
    assert not any("q_norm" in name for name in model.state_dict())


def test_a_repo_id_is_downloaded_before_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(7)
    model = nexusForCausalLM(_profile_config()).eval()
    staged = _write_source(tmp_path / "hf", _export_hf(model, fused_qkv=False))
    seen: dict[str, object] = {}

    def fake_download(repo_id: str, revision: str | None = None) -> Path:
        seen["repo_id"] = repo_id
        seen["revision"] = revision
        return staged

    monkeypatch.setattr(port_tool, "_download_repo", fake_download)
    convert("CohereLabs/tiny-aya-base", tmp_path / "nexus", dtype="float32", revision="main")
    assert seen == {"repo_id": "CohereLabs/tiny-aya-base", "revision": "main"}


def test_a_missing_local_path_is_not_treated_as_a_repo_id(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="neither a directory nor a repo id"):
        convert(tmp_path / "absent", tmp_path / "nexus")


def test_a_disabled_sliding_window_does_not_become_a_pattern() -> None:
    r"""Qwen ships ``sliding_window`` but has it off; reading the raw number is wrong."""

    hf = dict(_LLAMA_HF_CONFIG, sliding_window=32768, use_sliding_window=False)
    config = port_tool.build_config(hf)
    assert config.attention.layer_window_pattern == ""
    assert config.attention.layer_position_pattern == "rope"


def test_a_llama_style_checkpoint_ports_with_sequential_blocks(tmp_path: Path) -> None:
    r"""Llama: no window, RoPE on every layer, and norm after attention (sequential)."""

    config = ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=2,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=16,
        norm_style="plain",
        residual_scale=False,
        attention=AttentionConfig(
            scoring="dot_product", key_lens=False, layer_position_pattern="rope"
        ),
        recency=RecencyConfig(mode="none"),
        moe=MoEConfig(dense_layers=(0, 1)),
    )
    torch.manual_seed(8)
    model = nexusForCausalLM(config).eval()
    source = _write_source(
        tmp_path / "hf", _export_hf(model, fused_qkv=False), config=_LLAMA_HF_CONFIG
    )
    output = tmp_path / "nexus"

    converted = convert(source, output, dtype="float32")
    assert converted.parallel_residual is False
    assert converted.attention.layer_window_pattern == ""
    assert converted.attention.layer_position_pattern == "rope"
    assert converted.to_dict() == config.to_dict()

    restored = nexusForCausalLM.from_checkpoint(output).eval()
    ids = torch.randint(0, 64, (1, 6))
    with torch.no_grad():
        assert torch.equal(model(ids).logits, restored(ids).logits)


def test_the_converter_refuses_a_checkpoint_that_does_not_fit(tmp_path: Path) -> None:
    model = nexusForCausalLM(_profile_config()).eval()
    tensors = _export_hf(model, fused_qkv=False)
    tensors.pop("model.layers.1.mlp.down_proj.weight")
    source = _write_source(tmp_path / "hf", tensors)
    with pytest.raises(ValueError, match="missing"):
        convert(source, tmp_path / "nexus", dtype="float32")


_GEMMA_HF_CONFIG = {
    "architectures": ["Gemma3ForCausalLM"],
    "model_type": "gemma3_text",
    "attention_bias": False,
    "attn_logit_softcapping": None,
    "final_logit_softcapping": None,
    "head_dim": 8,
    "hidden_activation": "gelu_pytorch_tanh",
    "hidden_size": 20,
    "intermediate_size": 32,
    "max_position_embeddings": 16,
    "num_attention_heads": 2,
    "num_hidden_layers": 4,
    "num_key_value_heads": 1,
    "query_pre_attn_scalar": 8,
    "rms_norm_eps": 1e-6,
    "rope_local_base_freq": 10_000.0,
    "rope_theta": 1_000_000.0,
    "sliding_window": 4,
    "sliding_window_pattern": 3,
    "vocab_size": 64,
}

_GEMMA_VIE_HUB_CONFIG = {
    "architectures": ["Gemma3ForCausalLM"],
    "model_type": "gemma3_text",
    "attention_bias": False,
    "attn_logit_softcapping": None,
    "final_logit_softcapping": None,
    "head_dim": 256,
    "hidden_activation": "gelu_pytorch_tanh",
    "hidden_size": 1152,
    "intermediate_size": 6912,
    "max_position_embeddings": 32768,
    "num_attention_heads": 4,
    "num_hidden_layers": 26,
    "num_key_value_heads": 1,
    "query_pre_attn_scalar": 256,
    "rms_norm_eps": 1e-6,
    "rope_local_base_freq": 10_000,
    "rope_theta": 1_000_000,
    "sliding_window": 512,
    "sliding_window_pattern": 6,
    "vocab_size": 32768,
}


def _gemma_profile_config(**overrides: object) -> ModelConfig:
    r"""The nexus geometry that ``build_config`` must produce from ``_GEMMA_HF_CONFIG``."""

    fields: dict[str, object] = {
        "vocab_size": 64,
        "hidden_size": 20,
        "num_layers": 4,
        "num_attention_heads": 2,
        "shared_kv_heads": 1,
        "head_dimension": 8,
        "intermediate_size": 32,
        "max_context_length": 16,
        "norm_style": "plain",
        "norm_offset": True,
        "normalized_residual_stream": True,
        "scaled_embeddings": True,
        "parallel_residual": False,
        "residual_scale": False,
        "activation": "gelu_pytorch_tanh",
        "recency": RecencyConfig(mode="none"),
        "attention": AttentionConfig(
            scoring="dot_product",
            qk_norm=True,
            key_lens=False,
            attention_type="softmax",
            sliding_window=4,
            layer_window_pattern="local,local,full,local",
            layer_position_pattern="rope",
            rope_theta=1_000_000.0,
            rope_local_theta=10_000.0,
        ),
        "moe": MoEConfig(dense_layers=(0, 1, 2, 3)),
    }
    fields.update(overrides)
    return ModelConfig(**fields)  # type: ignore[arg-type]


def _export_gemma(model: nexusForCausalLM) -> dict[str, torch.Tensor]:
    r"""
    Write the nexus state dict under the names of a Gemma 3 checkpoint.

    Gemma has FOUR normalization tensors per layer, and their names do not map by any mechanical
    rule from
    Llama: ``post_attention_layernorm`` sits on the attention's contribution side, not on the
    residual stream side.

    """

    state = model.state_dict()
    config = model.config
    exported = {
        "model.embed_tokens.weight": state["embed_tokens.weight"],
        "model.norm.weight": state["norm.weight"],
    }
    query_width = config.num_attention_heads * config.head_dimension
    kv_width = config.shared_kv_heads * config.head_dimension
    for index in range(config.num_layers):
        source = f"transformer.layers.{index}"
        target = f"model.layers.{index}"
        exported[f"{target}.input_layernorm.weight"] = state[
            f"{source}.attention.input_norm.weight"
        ]
        exported[f"{target}.post_attention_layernorm.weight"] = state[
            f"{source}.post_attention_norm.weight"
        ]
        exported[f"{target}.pre_feedforward_layernorm.weight"] = state[
            f"{source}.pre_mlp_norm.weight"
        ]
        exported[f"{target}.post_feedforward_layernorm.weight"] = state[
            f"{source}.post_mlp_norm.weight"
        ]
        attention_prefix = f"{source}.attention.attention"
        query, key, value = state[f"{attention_prefix}.qkv_proj.weight"].split(
            [query_width, kv_width, kv_width], dim=0
        )
        exported[f"{target}.self_attn.q_proj.weight"] = query
        exported[f"{target}.self_attn.k_proj.weight"] = key
        exported[f"{target}.self_attn.v_proj.weight"] = value
        exported[f"{target}.self_attn.o_proj.weight"] = state[f"{attention_prefix}.o_proj.weight"]
        exported[f"{target}.self_attn.q_norm.weight"] = state[f"{attention_prefix}.q_norm.weight"]
        exported[f"{target}.self_attn.k_norm.weight"] = state[f"{attention_prefix}.k_norm.weight"]
        for projection in ("gate_proj", "up_proj", "down_proj"):
            exported[f"{target}.mlp.{projection}.weight"] = state[
                f"{source}.mlp.{projection}.weight"
            ]
    return exported


def _randomize_norms(model: nexusForCausalLM) -> None:
    r"""
    Give each normalization weight its own value, nonzero.

    A Gemma stack initializes with ``w = 0`` , so if a check uses that state as-is, two norms
    swapped in name
    still give identical logits: swapping two tensors changes nothing. New values make every
    mapping error
    arithmetically wrong.

    """

    state = model.state_dict()
    with torch.no_grad():
        for step, name in enumerate(sorted(key for key in state if key.endswith("norm.weight"))):
            state[name].uniform_(0.2 + 0.01 * step, 0.45 + 0.01 * step)


def test_a_gemma_checkpoint_round_trips_through_the_converter(tmp_path: Path) -> None:
    torch.manual_seed(3)
    model = nexusForCausalLM(_gemma_profile_config()).eval()
    _randomize_norms(model)
    source = _write_source(tmp_path / "hf", _export_gemma(model), config=_GEMMA_HF_CONFIG)
    output = tmp_path / "nexus"

    converted = convert(source, output, dtype="float32")
    restored = nexusForCausalLM.from_checkpoint(output).eval()

    assert converted.to_dict() == model.config.to_dict()
    assert converted.norm_offset is True
    assert converted.normalized_residual_stream is True
    assert converted.attention.rope_local_theta == 10_000.0
    assert converted.activation == "gelu_pytorch_tanh"

    ids = torch.randint(0, 64, (1, 6))
    with torch.no_grad():
        assert torch.equal(model(ids).logits, restored(ids).logits)


def test_the_gemma_window_cycle_places_the_global_layer_at_the_boundary() -> None:
    r"""
    ``is_sliding = (layer_idx + 1) % pattern``: the FIRST layer is not the global layer.

    Shifting the cycle by one position changes the window of the whole stack while still loading
    enough
    weights, so this check must compare every index rather than just count the global layers.

    """

    attention = port_tool.build_config(_GEMMA_HF_CONFIG).attention
    assert attention.layer_window_pattern == "local,local,full,local"
    assert [attention.window_for_layer(index) for index in range(4)] == [4, 4, None, 4]
    assert attention.layer_position_pattern == "rope"


def test_a_gemma_layer_types_keeps_rope_on_its_global_layers() -> None:
    r"""
    When the config ships ``layer_types`` , the window comes from it and position must still be
    RoPE.

    ``_pattern_from_layer_types`` carries Cohere2's assumption (full -> NoPE); keeping that
    assumption on a
    Gemma checkpoint would turn RoPE off on the global layers.

    """

    hf = dict(
        _GEMMA_HF_CONFIG,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    )
    config = port_tool.build_config(hf)
    assert config.attention.layer_window_pattern == "local,full,local,full"
    assert config.attention.layer_position_pattern == "rope"
    assert all(config.attention.position_mode_for_layer(index) == "rope" for index in range(4))


def test_the_norm_offset_comes_from_the_architecture_not_from_the_values() -> None:
    r"""
    A fine-tuned checkpoint has norm weights off from 0 but still offset form.

    Inferring the form from values would silently change its arithmetic just because someone
    else trained
    further, so the architecture must decide, and only one explicit choice may override it.

    """

    assert port_tool.build_config(_GEMMA_HF_CONFIG).norm_offset is True
    assert port_tool.build_config(_LLAMA_HF_CONFIG).norm_offset is False
    assert port_tool.build_config(_GEMMA_HF_CONFIG, norm_offset=False).norm_offset is False
    assert port_tool.build_config(_GEMMA_HF_CONFIG).normalized_residual_stream is False


def test_the_embedding_scale_follows_the_architecture_too() -> None:
    r"""
    Gemma scales the embedding by ``sqrt(hidden_size)`` at the input; other sources do not.

    Measured on a real checkpoint: without this factor the conversion still writes all 340
    tensors,
    ``from_checkpoint`` still accepts, and forward still runs -- only the first residual stream
    is 34 times
    smaller and the model emits gibberish instead of a sentence. A bug like that leaves no trace
    in the
    schema, so it has to be pinned from the source architecture itself.

    """

    assert port_tool.build_config(_GEMMA_HF_CONFIG).scaled_embeddings is True
    assert port_tool.build_config(_LLAMA_HF_CONFIG).scaled_embeddings is False


def test_the_converter_refuses_a_softcapping_source(tmp_path: Path) -> None:
    r"""nexus has no logit softcap; accepting a source that has one runs the wrong arithmetic."""

    for key, value in (("attn_logit_softcapping", 50.0), ("final_logit_softcapping", 30.0)):
        source = _write_source(
            tmp_path / f"hf-{key}",
            _export_gemma(nexusForCausalLM(_gemma_profile_config()).eval()),
            config=dict(_GEMMA_HF_CONFIG, **{key: value}),
        )
        with pytest.raises(ValueError, match="nexus cannot represent"):
            convert(source, tmp_path / f"out-{key}", dtype="float32")


def test_a_gemma_head_dim_cannot_be_inferred(tmp_path: Path) -> None:
    r"""256 != 1152 // 4: the division is a trap this source falls into right away."""

    with pytest.raises(ValueError, match="must state head_dim explicitly"):
        port_tool.build_config({k: v for k, v in _GEMMA_HF_CONFIG.items() if k != "head_dim"})
    assert port_tool.build_config(_LLAMA_HF_CONFIG).head_dimension == 8


def test_hidden_activation_is_read_from_the_gemma_key() -> None:
    r"""Gemma writes ``hidden_activation`` , Llama writes ``hidden_act`` -- and a missing read
    defaults to silu, silently changing the activation function of every MLP."""

    assert port_tool.build_config(_GEMMA_HF_CONFIG).activation == "gelu_pytorch_tanh"
    assert port_tool.build_config(dict(_GEMMA_HF_CONFIG, hidden_activation="silu")).activation == (
        "silu"
    )
    assert port_tool.build_config(_LLAMA_HF_CONFIG).activation == "silu"
    with pytest.raises(ValueError, match="unsupported activation"):
        port_tool.build_config(dict(_GEMMA_HF_CONFIG, hidden_activation="quick_gelu"))


def test_tanh_gelu_is_not_the_erf_gelu() -> None:
    r"""The two GELU families differ in the tails, so merging the names changes the experts'
    arithmetic."""

    from model.moe.moe import Expert

    value = torch.linspace(-4.0, 4.0, 33)
    with torch.no_grad():
        tanh_expert = Expert(4, 8, activation="gelu_pytorch_tanh")
        erf_expert = Expert(4, 8, activation="gelu")
        assert not torch.equal(tanh_expert._activate(value), erf_expert._activate(value))
        assert torch.allclose(
            tanh_expert._activate(value), torch.nn.functional.gelu(value, approximate="tanh")
        )


def test_the_gemma_vie_config_ports_at_the_published_parameter_count() -> None:
    r"""
    Exactly the 735,644,800 parameters on the hub, from the repo's real config with a trimmed
    vocab.

    ``convert()`` infers ``normalized_residual_stream`` from the two feed-forward norm tensors,
    ``parallel_residual`` from the presence of ``post_attention_layernorm`` and ``qk_norm`` from
    ``self_attn.q_norm.weight`` in the checkpoint, so this check passes exactly what it will
    infer: the Gemma
    config has no key for any of those three, and missing one of them builds a wrong block or
    13,312 missing
    parameters.

    """

    config = port_tool.build_config(
        _GEMMA_VIE_HUB_CONFIG,
        qk_norm=True,
        normalized_residual_stream=True,
        parallel_residual=False,
    )
    assert config.norm_offset is True
    assert config.normalized_residual_stream is True
    assert config.head_dimension == 256
    windows = config.attention.layer_window_pattern.split(",")
    assert [index for index, window in enumerate(windows) if window == "full"] == [5, 11, 17, 23]
    assert config.num_parameters == 735_644_800
    with torch.device("meta"):
        model = nexusForCausalLM(config)
    assert sum(p.numel() for p in model.parameters()) == 735_644_800
    assert len(model.state_dict()) == 288
    assert not any(
        name.endswith(("residual_scale.scale", "log_temperature", "key_lens"))
        for name in model.state_dict()
    )

    from model.loading import _nexus_moe_load_plan

    plan, _ = _nexus_moe_load_plan(model)
    sources = {source for _, names in plan for source in names}
    assert len(sources) == 340
    assert len(plan) == 288
    assert {
        name.partition("model.layers.0.")[2]
        for name in sources
        if name.startswith("model.layers.0.") and name.endswith("norm.weight")
    } == {
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight",
        "post_feedforward_layernorm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
    }


def test_the_cpt_config_describes_the_same_stack_as_the_port(tmp_path: Path) -> None:
    r"""The CPT config YAML must preserve exactly the stack the port tool builds."""

    import yaml

    from model.config import TrainingConfig, load_config, nexusConfig

    ported = port_tool.build_config(
        _GEMMA_VIE_HUB_CONFIG,
        qk_norm=True,
        normalized_residual_stream=True,
        parallel_residual=False,
    )
    cpt_path = tmp_path / "gemma-3-1b-vie-cpt.yaml"
    cpt_path.write_text(
        yaml.safe_dump(
            nexusConfig(
                name="gemma-3-1b-vie-cpt",
                model=ported,
                training=TrainingConfig(
                    sequence_length=2048,
                    batch_size=1,
                    mixed_precision="fp16",
                    speed_preset="off",
                ),
            ).to_dict(),
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    trained = load_config(cpt_path)
    assert trained.model.to_dict() == ported.to_dict()
    assert trained.model.num_parameters == 735_644_800
    assert trained.training.sequence_length <= trained.model.max_context_length
    assert trained.training.speed_preset == "off"
    assert trained.training.mixed_precision == "fp16"


def test_a_ported_gemma_checkpoint_trains_without_leaving_a_tensor_frozen(
    tmp_path: Path,
) -> None:
    r"""
    After loading it must keep training, not just run forward.

    Every path through ``--init-from`` leads to one gradient step, and a weight that receives no
    grad stays
    put while the logits are still right: the logits comparison in the round-trip test does not
    see it. This is
    where the two new FFN norms have to prove they sit on the transfer path and are not just
    names in the schema.

    """

    from model.config import TrainingConfig, nexusConfig
    from training.trainer.trainer import train_from_config

    torch.manual_seed(5)
    model = nexusForCausalLM(_gemma_profile_config()).eval()
    _randomize_norms(model)
    source = _write_source(tmp_path / "hf", _export_gemma(model), config=_GEMMA_HF_CONFIG)
    ported = tmp_path / "nexus"
    convert(source, ported, dtype="float32")

    config = ModelConfig.from_json(ported / "config.json")
    seeded = nexusForCausalLM.from_checkpoint(ported, config=config)
    before = {name: parameter.detach().clone() for name, parameter in seeded.named_parameters()}
    sequence_length = config.max_context_length
    ids = torch.arange(4, 4 + sequence_length).unsqueeze(0)

    result = train_from_config(
        nexusConfig(
            model=config,
            training=TrainingConfig(
                sequence_length=sequence_length,
                max_steps=2,
                warmup_steps=1,
                learning_rate=1e-3,
                checkpoint_dir=str(tmp_path / "ckpt"),
                num_workers=0,
                activation_checkpointing=False,
            ),
        ),
        model=seeded,
        dataset=[{"input_ids": ids.clone(), "labels": ids.clone()} for _ in range(2)],
        device="cpu",
    )

    assert result.global_step == 2
    assert torch.isfinite(torch.tensor(float(result.loss)))
    after = dict(seeded.named_parameters())
    moved = {name for name, value in before.items() if not torch.equal(value, after[name])}
    assert moved == set(before)
    assert any(name.endswith("pre_mlp_norm.weight") for name in moved)
    assert any(name.endswith("post_mlp_norm.weight") for name in moved)
    assert any(".post_attention_norm.weight" in name for name in moved)


def test_the_port_carries_the_tokenizer_but_not_its_added_tokens(tmp_path: Path) -> None:
    r"""
    A Gemma repo's ``added_tokens.json`` is multimodal residue, outside the embedding table.

    The source repo ships exactly one entry: ``<image_soft_token>`` = 32768 on a vocab trimmed
    to 32768 rows
    (ids 0...32767), while 240 real special tokens -- including ``<start_of_turn>`` -- were
    already inside
    ``tokenizer.json`` , which ``nexusTokenizer.load`` reads. Copying that file changes exactly
    one thing: any HF
    reader that appends it will report a vocabulary wider than the model's ``vocab_size`` , and
    id 32768 lands
    straight in the embedding table. So the port writes three tokenizer files and drops the
    fourth.

    """

    model = nexusForCausalLM(_profile_config()).eval()
    source = _write_source(tmp_path / "hf", _export_hf(model, fused_qkv=False))
    (source / "tokenizer.json").write_text("{}", encoding="utf-8")
    (source / "added_tokens.json").write_text('{"<image_soft_token>": 32768}', encoding="utf-8")
    output = tmp_path / "nexus"

    convert(source, output, dtype="float32")

    assert (output / "tokenizer.json").is_file()
    assert not (output / "added_tokens.json").exists()
