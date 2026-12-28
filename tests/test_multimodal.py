r"""Tests for the multimodal towers, placeholder binding and conditioning."""

from __future__ import annotations

import pytest
import torch

from model.config import ModelConfig, MoEConfig, nexusConfig
from model.core.model import nexusForCausalLM
from model.multimodal import (
    MODALITIES,
    PLACEHOLDER_TOKENS,
    AudioConfig,
    AudioEncoder,
    ImageConfig,
    ImageEncoder,
    MultimodalConfig,
    MultimodalEncoder,
    build_interleaved_embeds,
    build_media_positions_mask,
    build_multimodal_inputs_embeds,
    placeholder_token,
    placeholder_token_id,
    prepare_images,
    prepare_spectrogram,
)
from model.video import VideoConfig
from training.tokenizer import SimpleTokenizer, TokenizerConfig


def _image_config(**overrides: object) -> ImageConfig:
    values: dict[str, object] = {
        "image_height": 8,
        "image_width": 8,
        "patch_size": 4,
        "embed_dim": 16,
        "num_layers": 1,
        "num_heads": 2,
        "intermediate_size": 32,
    }
    values.update(overrides)
    return ImageConfig(**values)  # type: ignore[arg-type]


def _audio_config(**overrides: object) -> AudioConfig:
    values: dict[str, object] = {
        "num_mel_bins": 8,
        "num_time_frames": 8,
        "patch_size": 4,
        "embed_dim": 16,
        "num_layers": 1,
        "num_heads": 2,
        "intermediate_size": 32,
    }
    values.update(overrides)
    return AudioConfig(**values)  # type: ignore[arg-type]


def _video_config(**overrides: object) -> VideoConfig:
    values: dict[str, object] = {
        "num_frames": 2,
        "frame_height": 8,
        "frame_width": 8,
        "patch_size": 4,
        "embed_dim": 16,
        "num_layers": 1,
        "num_heads": 2,
        "intermediate_size": 32,
    }
    values.update(overrides)
    return VideoConfig(**values)  # type: ignore[arg-type]


def _tiny_model(max_context_length: int = 256) -> nexusForCausalLM:
    config = ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=64,
        max_context_length=max_context_length,
        moe=MoEConfig(num_experts=4),
    )
    model = nexusForCausalLM(config)
    model.eval()
    return model


def _encoder(**overrides: object) -> MultimodalEncoder:
    values: dict[str, object] = {
        "image": _image_config(),
        "audio": _audio_config(),
        "video": _video_config(),
    }
    values.update(overrides)
    multimodal = MultimodalConfig(
        image=values["image"],  # type: ignore[arg-type]
        audio=values["audio"],  # type: ignore[arg-type]
    )
    return MultimodalEncoder(multimodal, hidden_size=32, video=values["video"])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "overrides",
    [
        {"image_height": 0},
        {"image_width": 5},
        {"patch_size": 3},
        {"embed_dim": 0},
        {"num_layers": 0},
        {"num_heads": 0},
        {"embed_dim": 15},
        {"dropout": 1.0},
        {"rms_norm_eps": 0.0},
    ],
)
def test_image_config_rejects_invalid_values(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _image_config(**overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_mel_bins": 0},
        {"num_time_frames": 0},
        {"patch_size": 0},
        {"num_time_frames": 9},
        {"embed_dim": 0},
        {"num_heads": 0},
        {"embed_dim": 15},
        {"dropout": 1.0},
        {"rms_norm_eps": 0.0},
    ],
)
def test_audio_config_rejects_invalid_values(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _audio_config(**overrides)


def test_modality_token_counts() -> None:
    assert _image_config().patches_per_image == 4
    assert _image_config().tokens_per_image == 4
    assert _audio_config().patches_per_clip == 2
    assert _audio_config().tokens_per_clip == 2


def test_multimodal_config_rejects_unknown_sections() -> None:
    with pytest.raises(ValueError, match="unknown multimodal"):
        MultimodalConfig.from_dict({"video": {}})
    with pytest.raises(TypeError):
        MultimodalConfig(image=VideoConfig())  # type: ignore[arg-type]


def test_nexus_config_round_trips_the_multimodal_section() -> None:
    config = nexusConfig.from_dict(
        {
            "model": {
                "vocab_size": 32,
                "hidden_size": 8,
                "num_layers": 1,
                "num_attention_heads": 2,
                "shared_kv_heads": 1,
                "head_dimension": 4,
                "intermediate_size": 8,
                "max_context_length": 64,
            },
            "multimodal": {
                "image": {"image_height": 32, "image_width": 32, "patch_size": 8},
                "audio": {"num_mel_bins": 32, "num_time_frames": 64},
            },
        }
    )
    assert config.multimodal.image.tokens_per_image == 16
    assert config.multimodal.audio.tokens_per_clip == 16
    restored = nexusConfig.from_dict(config.to_dict())
    assert restored == config


def test_placeholder_tokens_cover_every_modality() -> None:
    assert set(MODALITIES) == set(PLACEHOLDER_TOKENS)
    for modality in MODALITIES:
        assert placeholder_token(modality) == PLACEHOLDER_TOKENS[modality]
    with pytest.raises(ValueError, match="unsupported modality"):
        placeholder_token("text")


def test_placeholder_token_id_resolves_and_reports_absence() -> None:
    tokenizer = SimpleTokenizer(
        TokenizerConfig(special_tokens=("[PAD]", "[UNK]", "[BOS]", "[EOS]", "<|image|>"))
    )
    assert placeholder_token_id(tokenizer, "image") == 4
    assert placeholder_token_id(tokenizer, "audio") is None
    assert placeholder_token_id(object(), "image") is None


def test_prepare_images_resizes_and_passes_through() -> None:
    config = _image_config()
    images = torch.rand(2, 3, 9, 9)
    resized = prepare_images(images, config)
    assert resized.shape == (2, 3, 8, 8)
    exact = prepare_images(torch.rand(3, 8, 8), config)
    assert exact.shape == (3, 8, 8)


@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros(1, 8, 8),
        torch.zeros(4, 8, 8),
        torch.full((3, 8, 8), 2.0),
        torch.zeros(3, 8, 8, dtype=torch.long),
    ],
)
def test_prepare_images_rejects_bad_inputs(bad: torch.Tensor) -> None:
    with pytest.raises((TypeError, ValueError)):
        prepare_images(bad, _image_config())


def test_prepare_spectrogram_pads_and_crops() -> None:
    config = _audio_config()
    padded = prepare_spectrogram(torch.randn(8, 5), config)
    assert padded.shape == (8, 8)
    assert torch.equal(padded[:, 5:], torch.zeros(8, 3))
    cropped = prepare_spectrogram(torch.randn(2, 8, 11), config)
    assert cropped.shape == (2, 8, 8)


@pytest.mark.parametrize(
    "bad",
    [
        torch.randn(4, 8),
        torch.randn(8),
        torch.randn(8, 8).unsqueeze(0).unsqueeze(0),
        torch.tensor([[float("nan")] * 8] * 8),
    ],
)
def test_prepare_spectrogram_rejects_bad_inputs(bad: torch.Tensor) -> None:
    with pytest.raises((TypeError, ValueError)):
        prepare_spectrogram(bad, _audio_config())


def test_image_encoder_returns_a_prefix_in_the_hidden_space() -> None:
    encoder = ImageEncoder(_image_config(), hidden_size=32)
    encoder.eval()
    out = encoder(torch.rand(2, 3, 8, 8))
    assert out.shape == (2, 4, 32)
    assert encoder.tokens_per_image == 4


def test_image_encoder_accepts_an_unbatched_image() -> None:
    encoder = ImageEncoder(_image_config(), hidden_size=32)
    out = encoder(torch.rand(3, 8, 8))
    assert out.shape == (1, 4, 32)


@pytest.mark.parametrize(
    "bad",
    [
        torch.rand(3, 9, 9),
        torch.rand(2, 4, 8, 8),
        torch.zeros(3, 8, 8, dtype=torch.long),
        torch.full((3, 8, 8), 5.0),
    ],
)
def test_image_encoder_rejects_bad_frames(bad: torch.Tensor) -> None:
    encoder = ImageEncoder(_image_config(), hidden_size=32)
    with pytest.raises((TypeError, ValueError)):
        encoder(bad)


def test_audio_encoder_returns_a_prefix_in_the_hidden_space() -> None:
    encoder = AudioEncoder(_audio_config(), hidden_size=32)
    encoder.eval()
    out = encoder(torch.randn(2, 8, 8))
    assert out.shape == (2, 2, 32)
    assert encoder.tokens_per_clip == 2
    assert encoder(torch.randn(8, 8)).shape == (1, 2, 32)


@pytest.mark.parametrize(
    "bad",
    [
        torch.randn(4, 8),
        torch.randn(8),
        torch.randn(8, 9),
        torch.zeros(8, 8, dtype=torch.long),
        torch.full((8, 8), float("inf")),
    ],
)
def test_audio_encoder_rejects_bad_clips(bad: torch.Tensor) -> None:
    encoder = AudioEncoder(_audio_config(), hidden_size=32)
    with pytest.raises((TypeError, ValueError)):
        encoder(bad)


def test_encoder_reports_modality_widths_and_rejects_unknown_modalities() -> None:
    encoder = _encoder()
    assert encoder.tokens_per_modality("image") == 4
    assert encoder.tokens_per_modality("video") == 8
    assert encoder.tokens_per_modality("audio") == 2
    with pytest.raises(ValueError, match="unsupported modality"):
        encoder.tokens_per_modality("text")
    assert set(encoder.towers) == set(MODALITIES)
    assert set(MultimodalEncoder(MultimodalConfig(), 32).towers) == {"image", "audio"}


def test_encoder_without_a_video_section_drops_the_tower() -> None:
    encoder = MultimodalEncoder(MultimodalConfig(), hidden_size=32)
    with pytest.raises(ValueError, match="unsupported modality"):
        encoder.encode(video=torch.rand(1, 2, 3, 8, 8))


def test_encode_media_concatenates_multiple_items_of_one_modality() -> None:
    encoder = _encoder()
    encoded = encoder.encode_media({"image": [torch.rand(3, 8, 8), torch.rand(3, 8, 8)]})
    assert set(encoded) == {"image"}
    assert encoded["image"].shape == (1, 8, 32)


def test_encode_media_rejects_empty_unknown_and_untenanted_requests() -> None:
    encoder = _encoder()
    with pytest.raises(ValueError, match="at least one modality"):
        encoder.encode_media({})
    with pytest.raises(ValueError, match="unsupported media modalities"):
        encoder.encode_media({"text": torch.rand(3, 8, 8)})
    with pytest.raises(ValueError, match="sequence must not be empty"):
        encoder.encode_media({"image": []})


def test_prefix_embeddings_orders_media_canonically() -> None:
    encoder = _encoder()
    prefix = encoder.prefix_embeddings(
        {
            "audio": torch.randn(8, 8),
            "video": torch.rand(2, 3, 8, 8),
            "image": torch.rand(3, 8, 8),
        }
    )
    assert prefix.shape == (1, 14, 32)
    assert encoder.tokens_for({"image": torch.rand(3, 8, 8), "audio": torch.randn(8, 8)}) == 6
    assert encoder.tokens_for({"image": [torch.rand(3, 8, 8)] * 3}) == 12


def test_build_multimodal_inputs_embeds_puts_media_ahead_of_the_prompt() -> None:
    model = _tiny_model()
    encoder = _encoder()
    input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    embeds = build_multimodal_inputs_embeds(
        model,
        encoder,
        {"image": torch.rand(3, 8, 8), "audio": torch.randn(8, 8)},
        input_ids,
    )
    assert embeds.shape == (1, 3 + 4 + 2, 32)
    assert torch.equal(embeds[:, 6:], model.embed_tokens(input_ids))


def test_build_interleaved_embeds_splices_media_at_placeholders() -> None:
    model = _tiny_model()
    encoder = _encoder()
    image_id, audio_id, text_id = 5, 6, 7
    input_ids = torch.tensor([[text_id, image_id, text_id, audio_id]], dtype=torch.long)
    media = encoder.encode_media({"image": torch.rand(3, 8, 8), "audio": torch.randn(8, 8)})
    embeds = build_interleaved_embeds(
        model, encoder, media, input_ids, {"image": image_id, "audio": audio_id}
    )
    assert embeds.shape == (1, 2 + 4 + 2, 32)
    text_embeds = model.embed_tokens(input_ids)
    assert torch.equal(embeds[:, :1], text_embeds[:, :1])
    assert torch.equal(embeds[:, 5:6], text_embeds[:, 2:3])
    assert torch.equal(embeds[:, 6:], media["audio"])


def test_interleaved_embeds_do_not_depend_on_the_media_mapping_order() -> None:
    r"""
    Media from one modality must not be bound into another modality's placeholders.

    The expansion concatenates the tower outputs into a flat source then gathers from
    it. The offsets into that source are emitted in ``MODALITIES`` order, so the
    concatenation must follow that order too: an order taken from the mapping puts
    the audio rows where the image offsets point, and the image placeholders get
    stuffed with audio vectors. All shapes still come out right, so only a value
    comparison against a per-chunk result catches it.
    """

    model = _tiny_model()
    encoder = _encoder()
    image_id, audio_id, text_id = 5, 6, 7
    input_ids = torch.tensor([[text_id, image_id, text_id, audio_id]], dtype=torch.long)
    encoded = encoder.encode_media({"image": torch.rand(3, 8, 8), "audio": torch.randn(8, 8)})
    image_width = encoder.tokens_per_modality("image")
    audio_width = encoder.tokens_per_modality("audio")

    def splice(media: dict[str, torch.Tensor]) -> torch.Tensor:
        return build_interleaved_embeds(
            model, encoder, media, input_ids, {"image": image_id, "audio": audio_id}
        )

    in_modalities_order = splice({"image": encoded["image"], "audio": encoded["audio"]})
    reversed_order = splice({"audio": encoded["audio"], "image": encoded["image"]})
    assert torch.equal(in_modalities_order, reversed_order)
    assert torch.equal(
        in_modalities_order[:, 1 : 1 + image_width], encoded["image"][:, :image_width]
    )
    assert torch.equal(
        in_modalities_order[:, 1 + image_width + 1 :], encoded["audio"][:, :audio_width]
    )


def test_interleaved_mask_marks_only_media_positions() -> None:
    encoder = _encoder()
    input_ids = torch.tensor([[5, 7, 6]], dtype=torch.long)
    mask = build_media_positions_mask(encoder, input_ids, {"image": 5, "audio": 6})
    assert mask.shape == (1, 4 + 1 + 2)
    assert mask[0].tolist() == [True] * 4 + [False] + [True] * 2
    empty = build_media_positions_mask(encoder, torch.tensor([[7, 7]]), {"image": 5})
    assert empty.shape == (1, 2)
    assert not empty.any()


def test_repeated_placeholders_of_one_modality_take_the_next_media_rows() -> None:
    r"""
    Each placeholder consumes the next ``tokens_per_modality`` rows.

    The expansion is a gather along the target axis, so the source rows must carry
    the number of preceding placeholders of the same modality. The first version
    skipped that cumulative count and gave every placeholder of a modality the
    *first* rows of the tower: shapes still come out right, so only a value
    comparison against a per-chunk result catches it.
    """

    model = _tiny_model()
    encoder = _encoder()
    image_id, text_id = 5, 7
    input_ids = torch.tensor([[image_id, text_id, image_id, image_id]], dtype=torch.long)
    media = encoder.encode_media({"image": [torch.rand(3, 8, 8) for _ in range(3)]})
    embeds = build_interleaved_embeds(model, encoder, media, input_ids, {"image": image_id})
    width = encoder.tokens_per_modality("image")
    assert embeds.shape == (1, 3 * width + 1, 32)
    for occurrence, dest_start in enumerate((0, 5, 9)):
        media_start = occurrence * width
        assert torch.equal(
            embeds[:, dest_start : dest_start + width],
            media["image"][:, media_start : media_start + width],
        ), f"placeholder {occurrence} read the wrong media rows"
    text_embeds = model.embed_tokens(input_ids)
    assert torch.equal(embeds[:, width : width + 1], text_embeds[:, 1:2])


def test_interleaved_paths_do_not_require_a_video_tower() -> None:
    r"""
    The default implementation owns only the image and audio towers.

    ``multimodal`` carries the image and audio part while ``video`` is a separate
    top-level entry, so an encoder without a video tower is a normal case. Resolving
    every width a prompt can set -- including video -- makes both helpers interleave
    an ``unsupported modality: 'video'`` before any placeholder is read, on exactly
    the configuration where the ``multimodal`` entry is packaged with a description.
    """

    encoder = _encoder(video=None)
    assert "video" not in encoder.towers
    input_ids = torch.tensor([[5, 7, 6]], dtype=torch.long)
    mask = build_media_positions_mask(encoder, input_ids, {"image": 5, "audio": 6})
    assert mask.shape == (1, 4 + 1 + 2)
    assert mask[0].tolist() == [True] * 4 + [False] + [True] * 2
    media = encoder.encode_media({"image": [torch.rand(3, 8, 8)], "audio": [torch.rand(8, 8)]})
    embeds = build_interleaved_embeds(
        _tiny_model(), encoder, media, input_ids, {"image": 5, "audio": 6}
    )
    assert embeds.shape == (1, 4 + 1 + 2, 32)


def test_interleaved_inputs_rejects_broken_pairings() -> None:
    model = _tiny_model()
    encoder = _encoder()
    media = encoder.encode_media({"image": torch.rand(3, 8, 8), "audio": torch.randn(8, 8)})
    placeholder_ids = {"image": 5, "audio": 6}
    with pytest.raises(ValueError, match="no audio media"):
        build_interleaved_embeds(
            model, encoder, {"image": media["image"]}, torch.tensor([[5, 6]]), placeholder_ids
        )
    with pytest.raises(ValueError, match="need 4 image positions"):
        build_interleaved_embeds(
            model,
            encoder,
            {"image": media["image"][:, :2]},
            torch.tensor([[5]]),
            placeholder_ids,
        )
    with pytest.raises(ValueError, match="never places"):
        build_interleaved_embeds(model, encoder, media, torch.tensor([[5]]), placeholder_ids)


def test_interleaved_embeds_feed_the_decoder() -> None:
    model = _tiny_model()
    encoder = _encoder()
    input_ids = torch.tensor([[5, 7, 7]], dtype=torch.long)
    media = encoder.encode_media({"image": torch.rand(3, 8, 8)})
    embeds = build_interleaved_embeds(model, encoder, media, input_ids, {"image": 5})
    with torch.inference_mode():
        output = model(inputs_embeds=embeds, logits_to_keep=1)
    assert output.logits.shape == (1, 1, 64)


def test_build_inputs_embeds_matches_the_model_prefix_path() -> None:
    model = _tiny_model()
    encoder = _encoder()
    media = {"video": torch.rand(2, 3, 8, 8)}
    embeds = build_multimodal_inputs_embeds(
        model, encoder, media, torch.tensor([[1, 2]], dtype=torch.long)
    )
    with torch.inference_mode():
        output = model(inputs_embeds=embeds, logits_to_keep=1)
    assert output.logits.shape == (1, 1, 64)


def test_nexus_config_multimodal_section_reaches_the_encoder() -> None:
    config = nexusConfig.from_dict(
        {
            "model": {
                "vocab_size": 32,
                "hidden_size": 8,
                "num_layers": 1,
                "num_attention_heads": 2,
                "shared_kv_heads": 1,
                "head_dimension": 4,
                "intermediate_size": 8,
                "max_context_length": 64,
            },
            "multimodal": {"image": {"image_height": 16, "image_width": 16}},
            "video": {"num_frames": 2},
        }
    )
    encoder = MultimodalEncoder(config.multimodal, 32, video=config.video)
    assert encoder.tokens_per_modality("image") == 1
    assert encoder.tokens_per_modality("video") == 32
    assert config.multimodal.audio == AudioConfig()
