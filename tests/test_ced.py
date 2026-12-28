r"""
Causal Encoder-Decoder (CED): configuration, layer classification, and forward.

CED (DeepSeek-V4.1-Flash, arXiv:2609.19969) splits the causal stack in two:
layers ``[0, encoder_layers)`` are a causal encoder, the remaining layers are
a decoder. Only the decoder's *global* (non-window) layers receive key/value
projected from the final encoder hidden state (``C_l = H_enc W_l^KV``) per
layer; local decoder layers (sliding window) keep local KV from their own
hidden state. The tests here pin that semantics down on a small CPU model.

"""

from __future__ import annotations

import pytest
import torch

from inference.kv_cache import PagedKVCache
from model.attention import PagedAttentionUnsupported
from model.config import (
    AttentionConfig,
    CEDConfig,
    ModelConfig,
    MoEConfig,
    RecencyConfig,
)
from model.core.model import nexusForCausalLM
from tools.surgery_ced import _ced_config, _inject_ced_weights


def _tiny_model_config(**overrides: bool) -> ModelConfig:
    attention = AttentionConfig(
        sliding_window=4,
        layer_window_pattern="local,full,local,full",
        layer_position_pattern="rope,rope,rope,rope",
    )
    values: dict[str, object] = dict(
        vocab_size=64,
        hidden_size=16,
        num_layers=4,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=16,
        norm_style="plain",
        norm_offset=True,
        normalized_residual_stream=True,
        scaled_embeddings=True,
        residual_scale=False,
        attention=attention,
        ced=CEDConfig(enabled=True, encoder_layers=2),
    )
    values.update(overrides)
    return ModelConfig(**values)  # type: ignore[arg-type]


def test_ced_is_disabled_by_default_and_round_trips() -> None:
    config = ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=2,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=16,
    )
    assert config.ced.enabled is False
    assert config.encoder_layers == 0
    assert config.is_ced_decoder_layer(0) is False
    assert config.is_ced_kv_layer(0) is False
    restored = ModelConfig.from_dict(config.to_dict())
    assert restored.ced == config.ced
    enabled = ModelConfig.from_dict(
        {**config.to_dict(), "ced": {"enabled": True, "encoder_layers": 1}}
    )
    assert enabled.encoder_layers == 1


def test_ced_config_rejects_invalid_layouts() -> None:
    base = dict(
        vocab_size=64,
        hidden_size=16,
        num_layers=4,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=16,
    )

    def ced(**kwargs: object) -> CEDConfig:
        return CEDConfig(**kwargs)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="positive"):
        CEDConfig(enabled=True, encoder_layers=0)
    with pytest.raises(ValueError, match="0 when ced is disabled"):
        CEDConfig(enabled=False, encoder_layers=2)
    with pytest.raises(TypeError, match="boolean"):
        CEDConfig(enabled=1, encoder_layers=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="smaller than num_layers"):
        ModelConfig(**base, ced=ced(enabled=True, encoder_layers=4))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="state-space"):
        ModelConfig(**base, ssm_layer_step=2, ced=ced(enabled=True, encoder_layers=2))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="state-space"):
        ModelConfig(
            **base,
            hybrid_layer_pattern="attn,ssm",
            ced=ced(enabled=True, encoder_layers=2),
        )  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="latent_kv_enable"):
        ModelConfig(
            **base,
            attention=AttentionConfig(latent_kv_enable=True, decoupled_head_dim=4),
            ced=ced(enabled=True, encoder_layers=2),
        )  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="'linear'"):
        ModelConfig(
            **base,
            attention=AttentionConfig(attention_type="linear"),
            ced=ced(enabled=True, encoder_layers=2),
        )  # type: ignore[arg-type]


def test_ced_kv_layer_classification() -> None:
    config = _tiny_model_config()
    assert config.is_ced_decoder_layer(0) is False
    assert config.is_ced_decoder_layer(1) is False
    assert config.is_ced_kv_layer(1) is False
    assert config.is_ced_decoder_layer(2) is True
    assert config.is_ced_kv_layer(2) is False
    assert config.is_ced_decoder_layer(3) is True
    assert config.is_ced_kv_layer(3) is True


def test_ced_backward_reaches_encoder_kv_projection() -> None:
    torch.manual_seed(0)
    model = nexusForCausalLM(_tiny_model_config())
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    out = model(input_ids=ids, labels=ids)
    loss = out.loss
    assert loss is not None
    loss.backward()
    grad = model.transformer.layers[3].attention.attention.ced_kv_proj.weight.grad  # type: ignore[union-attr]
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0


def test_ced_decoder_global_ignores_own_kv_rows() -> None:
    torch.manual_seed(0)
    model = nexusForCausalLM(_tiny_model_config()).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        baseline = model(input_ids=ids).logits
    layer = model.transformer.layers[3].attention.attention  # type: ignore[union-attr]
    with torch.no_grad():
        layer.qkv_proj.weight[16:].zero_()
        if layer.qkv_proj.bias is not None:
            layer.qkv_proj.bias[16:].zero_()
        after = model(input_ids=ids).logits
    assert torch.allclose(baseline, after, atol=1e-6)


def test_ced_share_global_kv_tiny_model_and_loader_plan() -> None:
    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=4,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=16,
        norm_style="plain",
        norm_offset=True,
        normalized_residual_stream=True,
        scaled_embeddings=True,
        residual_scale=False,
        attention=AttentionConfig(
            sliding_window=4,
            layer_window_pattern="local,full,local,full",
            layer_position_pattern="rope,rope,rope,rope",
        ),
        ced=CEDConfig(enabled=True, encoder_layers=2, share_global_kv=True),
    )
    assert config.ced.share_global_kv is True
    assert config._shared_ced_kv_parameters == 256
    assert config.num_parameters == sum(p.numel() for p in nexusForCausalLM(config).parameters())
    model = nexusForCausalLM(config)
    assert model.transformer.ced_kv_proj is not None
    assert model.transformer.layers[3].attention.attention.ced_kv_proj is None  # type: ignore[union-attr]
    assert model.transformer.layers[3].attention.attention.ced_shared_kv  # type: ignore[union-attr]
    assert model.transformer.layers[2].attention.attention.ced_shared_kv is False  # type: ignore[union-attr]

    ids = torch.tensor([[1, 2, 3, 4, 5]])
    out = model(input_ids=ids, labels=ids)
    assert out.loss is not None
    out.loss.backward()
    grad = model.transformer.ced_kv_proj.weight.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0

    from model.loading import _nexus_moe_load_plan

    with torch.device("meta"):
        plan_model = nexusForCausalLM(config)
    plan, _ = _nexus_moe_load_plan(plan_model)
    planned = {target for target, _ in plan}
    assert "transformer.ced_kv_proj.weight" in planned
    assert not any(
        "ced_kv_proj" in target and target.startswith("transformer.layers.") for target in planned
    )
    assert planned == set(plan_model.state_dict())


def test_ced_share_requires_ced_enabled() -> None:
    with pytest.raises(ValueError, match="requires ced.enabled"):
        CEDConfig(enabled=False, encoder_layers=0, share_global_kv=True)


def test_ced_share_rejects_mtp() -> None:
    with pytest.raises(ValueError, match="mtp_num_layers"):
        ModelConfig(
            vocab_size=64,
            hidden_size=16,
            num_layers=2,
            num_attention_heads=2,
            shared_kv_heads=1,
            head_dimension=8,
            intermediate_size=32,
            max_context_length=16,
            mtp_num_layers=1,
            ced=CEDConfig(enabled=True, encoder_layers=1, share_global_kv=True),
        )


def test_ced_cache_matches_full_forward() -> None:
    torch.manual_seed(0)
    model = nexusForCausalLM(_tiny_model_config()).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    with torch.no_grad():
        full = model(input_ids=ids).logits
        first = model(input_ids=ids[:, :3], use_cache=True)
        rest = model(
            input_ids=ids[:, 3:],
            past_key_values=first.past_key_values,
            use_cache=True,
        )
    assert torch.allclose(full[:, 3:], rest.logits, atol=1e-5)


def test_surgery_ced_config_and_transplant() -> None:
    source = {"num_layers": 4}
    target = _ced_config(source, 13)
    assert target["ced"] == {"enabled": True, "encoder_layers": 13, "share_global_kv": False}
    shared_target = _ced_config(source, 13, share_global_kv=True)
    assert shared_target["ced"] == {
        "enabled": True,
        "encoder_layers": 13,
        "share_global_kv": True,
    }

    state = {
        "model.layers.3.self_attn.k_proj.weight": torch.randn(2, 4),
        "model.layers.3.self_attn.v_proj.weight": torch.randn(2, 4),
    }
    injected, transplants = _inject_ced_weights(state, (3,))
    assert torch.equal(
        injected["model.layers.3.self_attn.ced_kv_proj.weight"],
        torch.cat(
            (
                state["model.layers.3.self_attn.k_proj.weight"],
                state["model.layers.3.self_attn.v_proj.weight"],
            ),
            dim=0,
        ),
    )
    assert transplants[0]["layer"] == 3
    with pytest.raises(KeyError):
        _inject_ced_weights({}, (3,))


def _lens_dot_ced_config(*, share_global_kv: bool, attention_bias: bool) -> ModelConfig:
    r"""CED config + 3B chat attention profile: lens_dot + lens_gate + RoPE."""

    return ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=4,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=16,
        norm_style="plain",
        residual_scale=False,
        attention_bias=attention_bias,
        attention=AttentionConfig(
            sliding_window=4,
            layer_window_pattern="local,full,local,full",
            layer_position_pattern="rope,rope,rope,rope",
            scoring="lens_dot",
            lens_gate=True,
            key_lens=True,
        ),
        recency=RecencyConfig(mode="none"),
        ced=CEDConfig(enabled=True, encoder_layers=2, share_global_kv=share_global_kv),
        moe=MoEConfig(num_experts=2, dense_layers=(0, 1, 2, 3)),
    )


def test_ced_lens_dot_attention_bias_matches_parameter_count() -> None:
    r"""
    CED + attention_bias must count the bias of ``ced_kv_proj`` fully.

    If ``num_parameters`` omits the bias, memory reports and schema checks will be
    off from the true parameter count right at the 3B chat config.

    """

    for share in (False, True):
        for bias in (False, True):
            config = _lens_dot_ced_config(share_global_kv=share, attention_bias=bias)
            model = nexusForCausalLM(config)
            assert sum(parameter.numel() for parameter in model.parameters()) == (
                config.num_parameters
            )
            if share:
                projection = model.transformer.ced_kv_proj
            else:
                projection = model.transformer.layers[3].attention.attention.ced_kv_proj
            assert projection is not None
            assert (getattr(projection, "bias", None) is not None) is bias


def test_ced_lens_dot_forward_and_backward_are_finite() -> None:
    r"""CED + lens_dot + lens_gate must run forward/backward on CPU."""

    torch.manual_seed(0)
    for share in (False, True):
        config = _lens_dot_ced_config(share_global_kv=share, attention_bias=True)
        model = nexusForCausalLM(config)
        ids = torch.randint(0, config.vocab_size, (1, 6))
        output = model(input_ids=ids, labels=ids)
        assert output.loss is not None
        assert torch.isfinite(output.loss).all()
        output.loss.backward()
        projection = (
            model.transformer.ced_kv_proj
            if share
            else model.transformer.layers[3].attention.attention.ced_kv_proj
        )
        assert projection is not None
        assert projection.weight.grad is not None
        assert torch.isfinite(projection.weight.grad).all()
        assert projection.weight.grad.abs().sum() > 0


def test_ced_paged_view_is_rejected() -> None:
    r"""CED global must not be mixed with its own page cache."""

    config = _lens_dot_ced_config(share_global_kv=False, attention_bias=True)
    model = nexusForCausalLM(config).eval()
    cache = PagedKVCache(
        num_layers=config.num_layers,
        num_kv_heads=config.shared_kv_heads,
        head_dimension=config.head_dimension,
        block_size=4,
        dtype=torch.float32,
    )
    cache.allocate(1)
    with pytest.raises(PagedAttentionUnsupported, match="CED"):
        with torch.no_grad():
            model(
                torch.randint(0, config.vocab_size, (1, 4)),
                past_key_values=cache.layer_views([0]),
            )


def test_surgery_ced_preserves_bias_and_shared_projection() -> None:
    r"""CED surgery must carry over the bias and the shared projection."""

    prefix = "model.layers.3.self_attn."
    state = {
        f"{prefix}k_proj.weight": torch.randn(2, 4),
        f"{prefix}v_proj.weight": torch.randn(2, 4),
        f"{prefix}k_proj.bias": torch.randn(2),
        f"{prefix}v_proj.bias": torch.randn(2),
    }
    injected, _ = _inject_ced_weights(state, (3,))
    assert torch.equal(
        injected[f"{prefix}ced_kv_proj.bias"],
        torch.cat((state[f"{prefix}k_proj.bias"], state[f"{prefix}v_proj.bias"]), dim=0),
    )
    shared, _ = _inject_ced_weights(state, (3,), share_global_kv=True)
    assert torch.equal(shared["model.ced_kv_proj.weight"], injected[f"{prefix}ced_kv_proj.weight"])
    assert torch.equal(shared["model.ced_kv_proj.bias"], injected[f"{prefix}ced_kv_proj.bias"])


def test_lens_gate_is_counted_in_num_parameters() -> None:
    r"""The lens gate is a real parameter; ``num_parameters`` must count it."""

    config = ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=2,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=16,
        attention=AttentionConfig(scoring="lens_dot", lens_gate=True, key_lens=True),
        recency=RecencyConfig(mode="none"),
    )
    model = nexusForCausalLM(config)
    assert sum(parameter.numel() for parameter in model.parameters()) == config.num_parameters
