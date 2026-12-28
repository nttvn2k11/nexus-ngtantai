r"""Tests for the video encoder and for text generation conditioned on video."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from model.config import ModelConfig, MoEConfig, load_config
from model.core.model import nexusForCausalLM
from model.video import (
    VideoConfig,
    VideoEncoder,
    build_inputs_embeds,
    prepare_frames,
    sample_frame_indices,
)


def _video_config(**overrides: object) -> VideoConfig:
    values: dict[str, object] = {
        "num_frames": 4,
        "frame_height": 16,
        "frame_width": 16,
        "patch_size": 8,
        "embed_dim": 32,
        "num_layers": 2,
        "num_heads": 4,
        "intermediate_size": 64,
    }
    values.update(overrides)
    return VideoConfig(**values)  # type: ignore[arg-type]


def _tiny_model(max_context_length: int = 96) -> nexusForCausalLM:
    config = ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=64,
        max_context_length=max_context_length,
        embedding_dropout=0.0,
        residual_dropout=0.0,
        moe=MoEConfig(num_experts=4),
    )
    model = nexusForCausalLM(config)
    model.eval()
    return model


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_frames": 0},
        {"frame_height": 17},
        {"patch_size": 3},
        {"embed_dim": 30},
        {"num_heads": 5},
        {"num_layers": 0},
        {"dropout": 1.0},
        {"rms_norm_eps": 0.0},
        {"frame_sampling": "random"},
    ],
)
def test_video_config_rejects_invalid_values(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        VideoConfig(**overrides)  # type: ignore[arg-type]


def test_video_config_token_counts() -> None:
    config = _video_config()
    assert config.patches_per_frame == 4
    assert config.tokens_per_clip == 16
    nexus = load_config(Path(__file__).parents[1] / "nexus" / "tiny_aya.yaml")
    assert nexus.video.num_frames == 8
    assert nexus.video.tokens_per_clip == 128
    assert type(nexus).from_dict(nexus.to_dict()) == nexus


def test_sample_frame_indices_uniform_endpoints_and_short_clips() -> None:
    assert sample_frame_indices(1, 4) == [0, 0, 0, 0]
    assert sample_frame_indices(10, 1) == [5]
    assert sample_frame_indices(6, 4) == [0, 2, 3, 5]
    short = sample_frame_indices(3, 6)
    assert len(short) == 6
    assert all(0 <= index < 3 for index in short)


def test_sample_frame_indices_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="total_frames"):
        sample_frame_indices(0, 4)
    with pytest.raises(ValueError, match="num_frames"):
        sample_frame_indices(4, 0)
    with pytest.raises(ValueError, match="sampling strategy"):
        sample_frame_indices(4, 2, strategy="random")


def test_prepare_frames_samples_and_resizes_single_clip() -> None:
    config = _video_config()
    video = torch.stack([torch.full((3, 20, 24), index / 5) for index in range(6)])
    frames = prepare_frames(video, config)
    assert frames.shape == (4, 3, 16, 16)
    assert frames[0].mean().item() == pytest.approx(0.0, abs=1e-6)
    assert frames[3].mean().item() == pytest.approx(1.0, abs=1e-6)


def test_prepare_frames_handles_batched_videos() -> None:
    config = _video_config()
    video = torch.rand(2, 6, 3, 20, 24)
    frames = prepare_frames(video, config)
    assert frames.shape == (2, 4, 3, 16, 16)


@pytest.mark.parametrize(
    "video",
    [
        torch.rand(3, 16, 16),
        torch.rand(6, 1, 16, 16),
        torch.zeros(6, 3, 16, 16, dtype=torch.long),
        torch.rand(0, 3, 16, 16),
    ],
)
def test_prepare_frames_rejects_invalid_videos(video: torch.Tensor) -> None:
    with pytest.raises((TypeError, ValueError)):
        prepare_frames(video, _video_config())


def test_video_encoder_forward_shapes() -> None:
    torch.manual_seed(0)
    config = _video_config()
    encoder = VideoEncoder(config, hidden_size=48)
    encoder.eval()
    single = encoder(torch.rand(4, 3, 16, 16))
    assert single.shape == (1, config.tokens_per_clip, 48)
    batched = encoder(torch.rand(2, 4, 3, 16, 16))
    assert batched.shape == (2, config.tokens_per_clip, 48)
    assert torch.isfinite(batched).all()


def test_video_encoder_separates_frames_and_patch_positions() -> None:
    r"""Identical frames still differ through the non-temporal positional embedding."""

    torch.manual_seed(0)
    config = _video_config()
    encoder = VideoEncoder(config, hidden_size=32)
    encoder.eval()
    frame = torch.rand(3, 16, 16)
    identical = frame.unsqueeze(0).repeat(config.num_frames, 1, 1, 1)
    output = encoder(identical)[0]
    patches = config.patches_per_frame
    assert not torch.allclose(output[0], output[patches], atol=1e-6)
    assert not torch.allclose(output[0], output[1], atol=1e-6)


def test_video_encoder_forward_backward_trains_the_tower() -> None:
    torch.manual_seed(0)
    config = _video_config(num_layers=1)
    encoder = VideoEncoder(config, hidden_size=32)
    frames = torch.rand(2, config.num_frames, 3, 16, 16, requires_grad=True)
    encoder(frames).sum().backward()
    assert frames.grad is not None
    assert encoder.projection.weight.grad is not None


def test_video_encoder_rejects_invalid_inputs() -> None:
    config = _video_config()
    encoder = VideoEncoder(config, hidden_size=32)
    with pytest.raises(ValueError, match="configured clip"):
        encoder(torch.rand(4, 3, 20, 24))
    with pytest.raises(ValueError, match="shape"):
        encoder(torch.rand(16, 16))
    with pytest.raises(ValueError, match="floating point"):
        encoder(torch.zeros(4, 3, 16, 16, dtype=torch.long))
    with pytest.raises(ValueError, match="hidden_size"):
        VideoEncoder(config, hidden_size=0)
    with pytest.raises(ValueError, match="finite"):
        encoder(torch.full((4, 3, 16, 16), float("nan")))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        prepare_frames(torch.full((4, 3, 16, 16), 2.0), config)


def test_build_inputs_embeds_concatenates_video_and_tokens() -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    config = _video_config()
    encoder = VideoEncoder(config, hidden_size=32)
    encoder.eval()
    ids = torch.randint(0, 64, (1, 5))
    embeds = build_inputs_embeds(model, encoder, torch.rand(6, 3, 20, 24), ids)
    assert embeds.shape == (1, config.tokens_per_clip + 5, 32)
    logits = model(inputs_embeds=embeds).logits
    assert logits.shape == (1, config.tokens_per_clip + 5, 64)


def test_build_inputs_embeds_rejects_batch_and_width_mismatch() -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    config = _video_config()
    video = torch.rand(4, 3, 16, 16)
    wrong_batch = VideoEncoder(config, hidden_size=32)
    with pytest.raises(ValueError, match="batch"):
        build_inputs_embeds(model, wrong_batch, video, torch.randint(0, 64, (2, 3)))
    wrong_width = VideoEncoder(config, hidden_size=48)
    with pytest.raises(ValueError, match="width"):
        build_inputs_embeds(model, wrong_width, video, torch.randint(0, 64, (1, 3)))


def test_generate_with_video_prefix_matches_uncached_greedy() -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    config = _video_config()
    encoder = VideoEncoder(config, hidden_size=32)
    encoder.eval()
    prefix = encoder(prepare_frames(torch.rand(4, 3, 16, 16), config))
    prompt = torch.randint(0, 64, (1, 4))
    generated = model.generate(prompt, max_new_tokens=3, temperature=0.0, prefix_embeds=prefix)
    assert generated.shape == (1, 7)
    reference: list[int] = []
    sequence = prompt.clone()
    with torch.no_grad():
        for _ in range(3):
            combined = torch.cat((prefix, model.embed_tokens(sequence)), dim=1)
            next_token = int(model(inputs_embeds=combined).logits[0, -1].argmax().item())
            reference.append(next_token)
            sequence = torch.cat([sequence, torch.tensor([[next_token]])], dim=1)
    assert generated[0, prompt.size(1) :].tolist() == reference


def test_generate_prefix_counts_toward_position_budget() -> None:
    torch.manual_seed(0)
    model = _tiny_model(max_context_length=32)
    prefix = torch.randn(1, 10, 32)
    prompt = torch.randint(0, 64, (1, 16))
    with pytest.raises(ValueError, match="prefix_embeds"):
        model.generate(prompt, max_new_tokens=7, prefix_embeds=prefix)
    ok = model.generate(prompt, max_new_tokens=6, temperature=0.0, prefix_embeds=prefix)
    assert ok.shape == (1, 22)


def test_generate_rejects_invalid_prefix_embeds() -> None:
    model = _tiny_model()
    prompt = torch.randint(0, 64, (2, 4))
    invalid_prefixes = [
        torch.randn(4, 32),
        torch.randn(1, 4, 32),
        torch.randn(2, 0, 32),
        torch.randn(2, 4, 16),
        torch.ones(2, 4, 32, dtype=torch.long),
    ]
    for prefix in invalid_prefixes:
        with pytest.raises((TypeError, ValueError)):
            model.generate(prompt, max_new_tokens=1, prefix_embeds=prefix)
    with pytest.raises(TypeError):
        model.generate(prompt, max_new_tokens=1, prefix_embeds="nope")  # type: ignore[arg-type]
