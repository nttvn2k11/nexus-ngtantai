r"""
Coverage for the model stack, aimed at branches the test suite never touches.

These tests are not a coverage exercise. Each test either runs a skip that
the code itself claims exists (a check, an edge condition, a dtype or device
rule), or compares a chunked/growing computation against a per-token
reference, because those are the two kinds of line that stay quiet precisely
because nothing is broken.

Model geometry is fixed and seeded throughout, so every number below is
reproducible and no test depends on real time or a GPU.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

try:
    from test_checkpoint import (
        _nexus_schema_config,
        _nexus_tiny_config,
        _write_nexus_safetensors,
    )
except ImportError:  # pragma: no cover
    from tests.test_checkpoint import (  # type: ignore[no-redef]
        _nexus_schema_config,
        _nexus_tiny_config,
        _write_nexus_safetensors,
    )

from torch import nn

from model.config import ModelConfig, MoEConfig, RecencyConfig
from model.core.model import nexusForCausalLM
from model.gating import ResidualScale, activate_gate
from model.moe.moe import Expert, MoEMLP
from model.mtp import MultiTokenPredictionHead
from model.reasoning import (
    ReasoningConfig,
    ReasoningGeneration,
    ReasoningTrace,
    build_answer_prompt,
    encode_marker_ids,
    split_reasoning_text,
    strip_answer_markers,
    validate_marker_ids,
    validate_marker_sequences,
)
from model.recency import RecencyPrior
from model.ssm import SelectiveStateSpace, StateSpaceBlock
from model.video import (
    VideoConfig,
    VideoEncoder,
    build_inputs_embeds,
    prepare_frames,
)

SEED = 20240917


def _config(**overrides: Any) -> ModelConfig:
    base: dict[str, Any] = {
        "vocab_size": 64,
        "hidden_size": 32,
        "num_layers": 2,
        "num_attention_heads": 4,
        "shared_kv_heads": 2,
        "head_dimension": 8,
        "intermediate_size": 64,
        "max_context_length": 128,
        "embedding_dropout": 0.0,
        "residual_dropout": 0.0,
    }
    base.update(overrides)
    return ModelConfig(**base)


def _model(seed: int = SEED, **overrides: Any) -> nexusForCausalLM:
    torch.manual_seed(seed)
    model = nexusForCausalLM(_config(**overrides))
    model.eval()
    return model


def _ids(rows: int = 2, length: int = 6, seed: int = 3) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 64, (rows, length), generator=generator)


def test_from_checkpoint_accepts_a_config_object_and_a_dtype(tmp_path: Path) -> None:
    r"""
    An explicit ``ModelConfig`` and a ``torch.dtype`` both override inference.

    Geometry comes from the caller's object and weights are converted after
    loading, so a checkpoint written in half precision still serves at full
    precision without a second file.
    """

    config = _nexus_tiny_config()
    _write_nexus_safetensors(tmp_path / "model.safetensors", config)
    model = nexusForCausalLM.from_checkpoint(tmp_path, config, dtype=torch.float32, strict=True)
    assert model.config == config
    assert model.embed_tokens.weight.dtype == torch.float32
    assert next(model.parameters()).dtype == torch.float32


def test_from_checkpoint_reads_the_config_path_it_is_given(tmp_path: Path) -> None:
    r"""A ``str``/``Path`` config is read as the nexus JSON schema, not something exotic."""

    config = _nexus_tiny_config()
    _write_nexus_safetensors(tmp_path / "model.safetensors", config)
    path = tmp_path / "elsewhere.json"
    path.write_text(json.dumps(_nexus_schema_config()), encoding="utf-8")
    model = nexusForCausalLM.from_checkpoint(tmp_path / "model.safetensors", path)
    assert model.config.hidden_size == _nexus_schema_config()["hidden_size"]
    assert model.config.vocab_size == config.vocab_size


def test_from_checkpoint_accepts_a_plain_mapping(tmp_path: Path) -> None:
    r"""Mapping form uses exactly the schema of ``ModelConfig.to_dict``."""

    config = _nexus_tiny_config()
    _write_nexus_safetensors(tmp_path / "model.safetensors", config)
    model = nexusForCausalLM.from_checkpoint(tmp_path, config.to_dict())
    assert model.config == config
    assert model.embed_tokens.weight.device.type == "cpu"


def test_forward_requires_exactly_one_input() -> None:
    model = _model()
    with pytest.raises(ValueError, match="input_ids or inputs_embeds"):
        model()


def test_forward_rejects_a_non_tensor_input_ids() -> None:
    r"""A list of token ids would otherwise reach ``F.embedding`` and blow up with a traceback."""

    model = _model()
    with pytest.raises(TypeError, match=re.escape("input_ids must be a torch.Tensor")):
        model([[1, 2, 3]])  # type: ignore[arg-type]


def test_forward_rejects_inputs_embeds_of_the_wrong_rank() -> None:
    model = _model()
    with pytest.raises(ValueError, match=r"inputs_embeds must have shape"):
        model(inputs_embeds=torch.zeros(2, 6, 32, 1))


def test_forward_rejects_inputs_embeds_of_the_wrong_width() -> None:
    r"""The width is checked here rather than inside the first projection."""

    model = _model()
    with pytest.raises(ValueError, match="hidden_size=32"):
        model(inputs_embeds=torch.zeros(2, 6, 31))


def test_segment_ids_must_be_a_matching_long_tensor() -> None:
    model = _model()
    with pytest.raises(ValueError, match=r"\[batch, sequence\]"):
        model(_ids(), segment_ids=torch.zeros(2, 6, 1, dtype=torch.long))
    with pytest.raises(ValueError, match="match hidden_states"):
        model(_ids(), segment_ids=torch.zeros(2, 5, dtype=torch.long))
    with pytest.raises(TypeError, match=re.escape("dtype torch.long")):
        model(_ids(), segment_ids=torch.zeros(2, 6, dtype=torch.int32))


def test_segment_ids_are_refused_alongside_a_kv_cache() -> None:
    r"""Segment describes a *packed* batch; the cache already carries that packing."""

    model = _model()
    ids = _ids()
    cache = model(ids, use_cache=True).past_key_values
    assert cache is not None
    with pytest.raises(ValueError, match="only supported without a KV cache"):
        model(ids[:, :1], past_key_values=cache, segment_ids=torch.zeros(2, 1, dtype=torch.long))


def test_return_logits_false_needs_labels() -> None:
    model = _model()
    with pytest.raises(ValueError, match="return_logits=False requires labels"):
        model(_ids(), return_logits=False)


def test_a_single_token_sequence_has_nothing_to_supervise() -> None:
    """Both the dense and truncated paths shift one token off the end of the sequence."""

    model = _model()
    single = _ids(rows=1, length=1)
    with pytest.raises(ValueError, match="no supervised tokens"):
        model(single, labels=single, return_logits=False, logits_to_keep=1)
    with pytest.raises(ValueError, match="no supervised tokens"):
        model(single, labels=single, logits_to_keep=1)


def test_logits_to_keep_must_be_an_integer_when_labels_are_given() -> None:
    r"""A per-row index list would slice the shift by the wrong length."""

    model = _model()
    ids = _ids()
    with pytest.raises(ValueError, match="must be an integer"):
        model(ids, labels=ids, logits_to_keep=[0, 0])


def test_trimmed_loss_drops_targets_that_cross_a_document_boundary() -> None:
    r"""The trimmed path also covers the boundary, or two targets would be misaligned."""

    model = _model()
    ids = _ids()
    packed = torch.tensor([[0, 0, 0, 0, 1, 1]]).expand(2, -1)
    with torch.no_grad():
        output = model(ids, labels=ids, logits_to_keep=2, segment_ids=packed)
        packed_logits = model(ids, segment_ids=packed).logits
    assert output.logits.shape[:2] == (2, 2)
    assert output.loss is not None and output.ce_loss is not None
    assert torch.isfinite(output.loss)
    assert torch.allclose(output.logits, packed_logits[:, -3:-1])


def test_a_trimmed_window_entirely_inside_boundaries_has_no_targets() -> None:
    model = _model()
    ids = _ids(rows=1)
    every_token_its_own_document = torch.arange(6, dtype=torch.long)[None]
    with pytest.raises(ValueError, match="no supervised tokens"):
        model(ids, labels=ids, logits_to_keep=2, segment_ids=every_token_its_own_document)


def test_the_lean_path_agrees_with_the_full_path_on_a_trimmed_window() -> None:
    r"""
    ``return_logits=False`` must trim the loss exactly as it trims the logits.

    The lean path has no separate ``logits_to_keep`` parameter, so letting the
    caller trim is the only way to keep "last k" meaning the same on both
    paths.
    """

    model = _model()
    ids = _ids()
    with torch.no_grad():
        full = model(ids, labels=ids, logits_to_keep=3)
        lean = model(ids, labels=ids, logits_to_keep=3, return_logits=False)
    assert full.logits.shape[1] == 3
    assert lean.logits.shape[1] == 0
    assert torch.allclose(lean.ce_loss, full.ce_loss)


@pytest.mark.parametrize("keep", [2, 3])
def test_the_prototype_term_joins_the_loss_on_both_objectives(keep: int) -> None:
    r"""The auxiliary term is added to both the full and the lean objective."""

    torch.manual_seed(SEED)
    model = nexusForCausalLM(_config(moe=MoEConfig(num_experts=4, prototype_repulsion_coef=0.25)))
    model.train()
    ids = _ids()
    with torch.no_grad():
        full = model(ids, labels=ids, logits_to_keep=keep)
        lean = model(ids, labels=ids, logits_to_keep=keep, return_logits=False)
    for output in (full, lean):
        assert output.prototype_repulsion is not None
        assert output.aux_loss is not None and output.ce_loss is not None
        assert torch.allclose(output.aux_loss, 0.25 * output.prototype_repulsion)
        assert torch.allclose(output.loss, output.ce_loss + output.aux_loss)


def test_the_full_loss_drops_document_boundaries() -> None:
    r"""
    ``logits_to_keep=0`` plus the segment still has to cover the boundary.

    ``segment_ids`` also rewrites the attention mask, so the packed run
    produces different logits than a normal run; the reference must come from
    the packed forward, otherwise the comparison would let the two effects
    mask each other.
    """

    model = _model()
    ids = _ids(rows=1)
    segments = torch.tensor([[0, 0, 0, 1, 1, 1]])
    with torch.no_grad():
        plain = model(ids, labels=ids).ce_loss
        packed = model(ids, labels=ids, segment_ids=segments).ce_loss
        logits = model(ids, segment_ids=segments).logits
        shift_logits = logits[:, :-1]
        targets = ids[:, 1:].masked_fill(segments[:, 1:] != segments[:, :-1], -100)
        expected = nn.functional.cross_entropy(
            shift_logits.reshape(-1, model.config.vocab_size), targets.reshape(-1)
        )
    assert plain is not None and packed is not None
    assert not torch.allclose(plain, packed)
    assert torch.allclose(packed, expected)


def test_per_row_logits_to_keep_selects_one_position_per_row() -> None:
    r"""An index tensor selects that column for each row of the batch."""

    model = _model()
    ids = _ids(rows=2, length=5)
    picks = torch.tensor([0, 4])
    with torch.no_grad():
        selected = model(ids, logits_to_keep=picks)
        full = model(ids).logits
    assert selected.logits.shape == (2, 1, model.config.vocab_size)
    assert torch.allclose(selected.logits[:, 0], full[torch.arange(2), picks])


def test_per_row_logits_to_keep_must_cover_the_batch() -> None:
    model = _model()
    with pytest.raises(ValueError, match="must match the batch size"):
        model(_ids(rows=2), logits_to_keep=torch.tensor([0]))


def test_the_prediction_heads_share_the_models_own_projection() -> None:
    r"""
    ``lm_head`` when it exists, the embedding table when it does not.

    A second table would train independently of the main head and the two
    would drift apart, so the heads must point at the module the model
    actually has.
    """

    untied = _model(tie_embeddings=False)
    assert untied.lm_head is not None
    assert untied._vocab_projection() is untied.lm_head

    tied = _model(tie_embeddings=True)
    assert tied.lm_head is None
    projection = tied._vocab_projection()
    assert torch.equal(projection.weight, tied.embed_tokens.weight)


def test_mtp_label_masks_stop_at_the_sequence_end() -> None:
    r"""
    Depth ``d`` needs ``length - d - 1`` targets, so a short sequence runs out.

    Returning a shorter list than the head depth keeps the list aligned with
    the head's logits instead of padding it with an empty mask.
    """

    labels = torch.zeros(1, 3, dtype=torch.long)
    masks = nexusForCausalLM._mtp_label_masks(labels, 3, None)
    assert len(masks) == 1
    assert masks[0].shape == (1, 1)


def test_a_deeper_head_masks_a_wider_document_gap() -> None:
    r"""
    A target before ``d + 1`` steps must be in the same document.

    A shared mask cannot express this: the distance to check grows with
    depth, so dropping the segment check would let a depth-3 head be
    supervised on a token belonging to the next packed document.
    """

    labels = torch.tensor([[5, -100, 6, 7, 8, 9, 10, 11]])
    segments = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    masks = nexusForCausalLM._mtp_label_masks(labels, 3, segments)
    assert [mask.shape for mask in masks] == [(1, 6), (1, 5), (1, 4)]
    assert masks[0][0].tolist() == [True, True, False, False, True, True]
    assert masks[1][0].tolist() == [True, False, False, False, True]
    assert masks[2][0].tolist() == [False, False, False, False]


def test_chunked_loss_matches_a_masked_reference() -> None:
    model = _model()
    ids = _ids(rows=1)
    hidden = model.norm(torch.randn(1, 6, model.config.hidden_size))
    segments = torch.tensor([[0, 0, 1, 1, 1, 1]])
    with torch.no_grad():
        packed = model._chunked_loss(hidden, ids, segment_ids=segments)
        plain = model._chunked_loss(hidden, ids, segment_ids=None)
        logits = model._project_vocab(hidden[:, :-1])
        targets = ids[:, 1:].masked_fill(segments[:, 1:] != segments[:, :-1], -100)
        expected = nn.functional.cross_entropy(
            logits.reshape(-1, model.config.vocab_size), targets.reshape(-1)
        )
    assert torch.allclose(packed, expected)
    assert not torch.allclose(packed, plain)


def test_chunked_loss_refuses_a_fully_ignored_window() -> None:
    r"""An empty denominator silently yields NaN; masking it turns it into an error."""

    model = _model()
    hidden = model.norm(torch.randn(1, 6, model.config.hidden_size))
    with pytest.raises(ValueError, match="no supervised tokens"):
        model._chunked_loss(hidden, torch.full((1, 6), -100, dtype=torch.long), segment_ids=None)


def test_the_loss_chunk_size_stays_inside_the_logits_budget() -> None:
    r"""
    A large vocabulary makes the chunk shrink rather than peak the memory.

    The projection is the only loss term that grows with ``vocab_size``, so a
    token count alone does not bound memory; an element budget does.
    """

    from model.core.model_helpers import _LOSS_CHUNK_ELEMENTS, _LOSS_CHUNK_SIZE, _loss_chunk_size

    assert _loss_chunk_size(64) == _LOSS_CHUNK_SIZE
    assert _loss_chunk_size(0) == _LOSS_CHUNK_SIZE
    vocab = _LOSS_CHUNK_ELEMENTS // 3
    chunk = _loss_chunk_size(vocab)
    assert chunk < _LOSS_CHUNK_SIZE
    assert chunk * vocab <= _LOSS_CHUNK_ELEMENTS
    assert chunk >= 1


def test_the_chunked_loss_does_not_depend_on_the_chunk_size() -> None:
    r"""Chunking the sequence differently must not change the reported loss."""

    model = _model()
    ids = _ids(rows=1)
    hidden = model.norm(torch.randn(1, 6, model.config.hidden_size))
    with torch.no_grad():
        fine = model._chunked_loss(hidden, ids, segment_ids=None, chunk_size=1)
        coarse = model._chunked_loss(hidden, ids, segment_ids=None, chunk_size=100)
    assert torch.allclose(fine, coarse)


def test_chunked_ce_and_z_matches_a_full_reference() -> None:
    r"""Enabling z-loss must not disturb the accompanying cross-entropy."""

    model = _model()
    ids = _ids(rows=1)
    hidden = model.norm(torch.randn(1, 6, model.config.hidden_size))
    with torch.no_grad():
        ce, z = model._chunked_ce_and_z(hidden, ids, segment_ids=None, z_loss=True)
        plain = model._chunked_loss(hidden, ids, segment_ids=None)
        logits = model._project_vocab(hidden[:, :-1])
        targets = ids[:, 1:]
        expected_ce = nn.functional.cross_entropy(
            logits.reshape(-1, model.config.vocab_size), targets.reshape(-1)
        )
        valid = targets != -100
        partition = torch.logsumexp(logits.float(), dim=-1)
        expected_z = (partition * partition)[valid].mean()
    assert z is not None
    assert torch.allclose(ce, plain)
    assert torch.allclose(ce, expected_ce, rtol=1e-5)
    assert torch.allclose(z, expected_z, rtol=1e-5)
    assert float(z) > 0.0


def test_the_chunked_loss_accepts_a_counted_number_of_targets() -> None:
    r"""
    The caller can hand the loss the count of supervised targets.

    That number is what the loss divides by, and reading it back from the
    accelerator costs one synchronization per microbatch — a round the
    accumulated window could otherwise have overlapped with the next forward
    step. The caller counts targets and passes the number, and the loss must
    come out the same either way.
    """

    model = _model()
    ids = _ids(rows=2)
    ids[0, 1] = -100
    hidden = model.norm(torch.randn(2, 6, model.config.hidden_size))
    count = int((ids[:, 1:] != -100).sum())
    with torch.no_grad():
        counted_ce, counted_z = model._chunked_ce_and_z(hidden, ids, segment_ids=None, z_loss=True)
        given_ce, given_z = model._chunked_ce_and_z(
            hidden, ids, segment_ids=None, z_loss=True, supervised_count=count
        )
    assert given_z is not None
    assert torch.equal(counted_ce, given_ce)
    assert torch.equal(counted_z, given_z)


def test_the_z_loss_reads_the_gathered_logit_instead_of_the_whole_softmax() -> None:
    r"""
    z-loss on logits must not materialize the chunk's log-softmax.

    Softmax over tens of thousands of classes is the memory-bandwidth-bound
    part of the loss, and log-softmax is a second tensor the size of the
    chunk. Per-token cross-entropy is the log-partition minus the gathered
    logit, the same number: IEEE subtraction is exact, so ``lse - x`` and
    ``-(x - lse)`` match bit for bit.
    """

    model = _model()
    ids = _ids(rows=1)
    hidden = model.norm(torch.randn(1, 6, model.config.hidden_size))
    projected: list[tuple[int, ...]] = []
    original = model._project_vocab  # noqa: SLF001

    def spy(hidden_states: torch.Tensor) -> torch.Tensor:
        logits = original(hidden_states)
        projected.append(tuple(logits.shape))
        return logits

    with torch.no_grad():
        model._project_vocab = spy  # type: ignore[method-assign]
        ce, z = model._chunked_ce_and_z(hidden, ids, segment_ids=None, z_loss=True)
        logits = model._project_vocab(hidden[:, :-1])
        targets = ids[:, 1:]
        expected_ce = nn.functional.cross_entropy(
            logits.reshape(-1, model.config.vocab_size), targets.reshape(-1)
        )
        partition = torch.logsumexp(logits.float(), dim=-1)
        expected_z = (partition * partition)[targets != -100].mean()
    assert z is not None
    assert torch.allclose(ce, expected_ce, rtol=1e-5)
    assert torch.allclose(z, expected_z, rtol=1e-5)
    assert len(projected) == 2


def test_enabling_the_z_loss_regularizes_the_logits_without_touching_the_ce() -> None:
    r"""
    The regularizer feeds the auxiliary term; cross-entropy is unchanged.

    Two models are seeded identically, so the only difference between the two
    reported losses is the z term the coefficient turns on.
    """

    ids = _ids(rows=1)
    plain = _model()
    regularized = _model(z_loss_coef=1e-3)
    with torch.no_grad():
        baseline = plain(input_ids=ids, labels=ids, return_logits=False)
        trained = regularized(input_ids=ids, labels=ids, return_logits=False)
    assert baseline.aux_loss is not None and trained.aux_loss is not None
    assert baseline.ce_loss is not None and trained.ce_loss is not None
    assert float(baseline.aux_loss) == 0.0
    assert torch.allclose(baseline.ce_loss, trained.ce_loss)
    assert float(trained.aux_loss) > 0.0
    assert torch.allclose(trained.loss, trained.ce_loss + trained.aux_loss)


def test_segment_mask_rejects_a_mis_shaped_2d_mask() -> None:
    segments = torch.zeros(2, 6, dtype=torch.long)
    with pytest.raises(ValueError, match="2D attention_mask must match"):
        nexusForCausalLM._segment_attention_mask(segments, torch.ones(2, 5), torch.device("cpu"))


def test_segment_mask_accepts_a_4d_mask_and_rejects_a_mis_shaped_one() -> None:
    segments = torch.zeros(2, 6, dtype=torch.long)
    keep = torch.tril(torch.ones(2, 1, 6, 6))
    masked = nexusForCausalLM._segment_attention_mask(segments, keep, torch.device("cpu"))
    assert masked.shape == (2, 1, 6, 6)
    with pytest.raises(ValueError, match="4D attention_mask must match"):
        nexusForCausalLM._segment_attention_mask(
            segments, torch.ones(2, 1, 5, 5), torch.device("cpu")
        )


def test_segment_mask_rejects_a_mask_that_is_neither_2d_nor_4d() -> None:
    segments = torch.zeros(2, 6, dtype=torch.long)
    with pytest.raises(ValueError, match="must be 2D or 4D"):
        nexusForCausalLM._segment_attention_mask(segments, torch.ones(2, 6, 6), torch.device("cpu"))


def test_generation_rejects_a_non_tensor_prompt() -> None:
    model = _model()
    with pytest.raises(TypeError, match=re.escape("input_ids must be a torch.Tensor")):
        model._validate_input_ids("1 2 3")  # type: ignore[arg-type]


def test_generation_rejects_a_non_integer_pad_token() -> None:
    r"""``bool`` is ``int`` in Python, but ``True`` is not a token id."""

    model = _model()
    with pytest.raises(TypeError, match="pad_token_id must be an integer"):
        model._validate_sampling_options(1.0, 1.0, "0")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="pad_token_id must be an integer"):
        model._validate_sampling_options(1.0, 1.0, True)  # type: ignore[arg-type]


def test_generation_rejects_stop_tokens_that_are_not_a_sequence() -> None:
    r"""A string would iterate character by character into meaningless token ids."""

    model = _model()
    with pytest.raises(TypeError, match="must be a sequence of token ids"):
        model._validate_stop_token_ids("</s>")  # type: ignore[arg-type]


def test_generation_rejects_out_of_vocabulary_stop_tokens() -> None:
    model = _model()
    with pytest.raises(ValueError, match="valid token ids"):
        model._validate_stop_token_ids([model.config.vocab_size])
    with pytest.raises(ValueError, match="valid token ids"):
        model._validate_stop_token_ids([True])  # type: ignore[list-item]


def test_generate_with_reasoning_refuses_a_prompt_longer_than_the_context() -> None:
    model = _model(max_context_length=8)
    with pytest.raises(ValueError, match="prompt length exceeds max_context_length"):
        model.generate_with_reasoning(_ids(rows=1, length=9), max_reasoning_tokens=1)


def test_expert_rejects_an_unknown_activation() -> None:
    with pytest.raises(ValueError, match="unsupported activation"):
        Expert(8, 16, activation="tanh")


@pytest.mark.parametrize(
    ("name", "reference"),
    [
        ("gelu", torch.nn.functional.gelu),
        ("relu", torch.nn.functional.relu),
        ("silu", torch.nn.functional.silu),
        ("swish", torch.nn.functional.silu),
    ],
)
def test_expert_activation_matches_its_torch_function(name: str, reference: Any) -> None:
    torch.manual_seed(SEED)
    expert = Expert(8, 16, activation=name)
    value = torch.randn(4, 8)
    with torch.no_grad():
        assert torch.allclose(expert._activate(value), reference(value))


class _RecordingLinear(nn.Linear):
    r"""A projection that records what it was asked to compute."""

    def __init__(self, source: nn.Linear) -> None:
        super().__init__(source.in_features, source.out_features, bias=source.bias is not None)
        with torch.no_grad():
            self.weight.copy_(source.weight)
        self.seen: list[tuple[int, ...]] = []

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        self.seen.append(tuple(value.shape))
        return super().forward(value)


def test_a_dtype_mismatched_expert_delegates_to_its_projections() -> None:
    r"""
    The cached fused weights are float32, so float64 activations don't use them.

    With no skip, activations go straight into ``F.linear`` against the float32
    stack. Both end in a dtype error, but only one tells the caller which
    projection is broken, so the test asserts delegation rather than the error
    message.
    """

    torch.manual_seed(SEED)
    expert = Expert(8, 16)
    gate = _RecordingLinear(expert.gate_proj)
    up = _RecordingLinear(expert.up_proj)
    expert.gate_proj = gate
    expert.up_proj = up
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="same dtype"):
            expert._gate_up(torch.randn(3, 8, dtype=torch.float64))
    assert gate.seen == [(3, 8)]
    assert up.seen == []


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"num_experts": 1}, "at least 2 experts"),
        ({"num_experts": 4, "num_experts_per_tok": 5}, r"\[1, num_experts\]"),
        ({"encode_active_fraction": 0.0}, "encode_active_fraction"),
        ({"decode_active_fraction": 1.5}, "decode_active_fraction"),
        ({"router_jitter": 1.5}, "router_jitter"),
        ({"route_mode": "greedy"}, "route_mode must be one of"),
        ({"expert_choice_capacity_factor": 0.0}, "expert_choice_capacity_factor"),
        ({"route_bias_rate": 0.0}, "route_bias_rate"),
        ({"route_bias_init": math.inf}, "route_bias_init"),
        (
            {"route_mode": "expert_choice", "route_bias_enable": True},
            "redundant with route_mode",
        ),
    ],
)
def test_moe_refuses_routing_geometries_it_cannot_serve(
    kwargs: dict[str, Any], message: str
) -> None:
    r"""Each of these is a silent routing mistake if it slipped through."""

    with pytest.raises(ValueError, match=message):
        MoEMLP(8, 16, **{"num_experts": 4, **kwargs})


def _video_config(**overrides: Any) -> VideoConfig:
    values: dict[str, Any] = {
        "num_frames": 4,
        "frame_height": 16,
        "frame_width": 16,
        "patch_size": 8,
        "embed_dim": 32,
        "num_layers": 1,
        "num_heads": 4,
        "intermediate_size": 64,
    }
    values.update(overrides)
    return VideoConfig(**values)


def test_encoder_reports_its_prefix_length() -> None:
    r"""``tokens_per_clip`` must match what ``forward`` actually emits."""

    torch.manual_seed(SEED)
    config = _video_config()
    encoder = VideoEncoder(config, hidden_size=32).eval()
    frames = torch.rand(1, config.num_frames, 3, 16, 16, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        out = encoder(frames)
    assert encoder.tokens_per_clip == config.tokens_per_clip
    assert out.shape == (1, encoder.tokens_per_clip, 32)
    assert encoder.tokens_per_clip == config.num_frames * config.patches_per_frame


def test_encoder_rejects_frames_that_are_not_a_tensor() -> None:
    encoder = VideoEncoder(_video_config(), hidden_size=32)
    with pytest.raises(TypeError, match=re.escape("frames must be a torch.Tensor")):
        encoder([[0.0]])  # type: ignore[arg-type]


def test_prepare_frames_rejects_a_non_tensor_video() -> None:
    with pytest.raises(TypeError, match=re.escape("video must be a torch.Tensor")):
        prepare_frames("clip.mp4", _video_config())  # type: ignore[arg-type]


def test_prepare_frames_rejects_a_degenerate_frame() -> None:
    r"""A zero-sized frame cannot be resized, so the error must come first."""

    with pytest.raises(ValueError, match="positive spatial size"):
        prepare_frames(torch.zeros(4, 3, 0, 8), _video_config())


def test_build_inputs_embeds_needs_an_embedding_capable_model() -> None:
    encoder = VideoEncoder(_video_config(), hidden_size=32)
    video = torch.rand(1, 4, 3, 8, 8)
    with pytest.raises(ValueError, match="embed_tokens"):
        build_inputs_embeds(nn.Linear(4, 4), encoder, video, torch.zeros(1, 2, dtype=torch.long))


def test_build_inputs_embeds_needs_a_2d_long_token_tensor() -> None:
    model = _model()
    encoder = VideoEncoder(_video_config(), hidden_size=model.config.hidden_size)
    video = torch.rand(1, 4, 3, 8, 8)
    with pytest.raises(TypeError, match="2D token tensor"):
        build_inputs_embeds(model, encoder, video, torch.zeros(2, dtype=torch.long))
    with pytest.raises(ValueError, match=re.escape("dtype torch.long")):
        build_inputs_embeds(model, encoder, video, torch.zeros(1, 2, dtype=torch.int32))


def test_build_inputs_embeds_requires_one_device() -> None:
    r"""Mixing a meta tower with a real encoder would read garbage silently."""

    model = _model().to_empty(device="meta")
    encoder = VideoEncoder(_video_config(), hidden_size=32)
    video = torch.rand(1, 4, 3, 8, 8)
    with pytest.raises(ValueError, match="encoder and language model"):
        build_inputs_embeds(model, encoder, video, torch.zeros(1, 2, dtype=torch.long))

    encoder = encoder.to_empty(device="meta")
    with pytest.raises(ValueError, match="input_ids and language model"):
        build_inputs_embeds(model, encoder, video, torch.zeros(1, 2, dtype=torch.long))


def _mtp_model(depth: int = 1) -> nexusForCausalLM:
    return _model(num_layers=depth + 1, mtp_num_layers=depth, mtp_loss_weight=0.1)


def test_prediction_heads_refuse_a_depth_the_model_does_not_have() -> None:
    with pytest.raises(ValueError, match="mtp_num_layers > 0"):
        MultiTokenPredictionHead(_config(mtp_num_layers=0))
    with pytest.raises(ValueError, match="smaller than num_layers"):
        MultiTokenPredictionHead(SimpleNamespace(mtp_num_layers=2, num_layers=2))  # type: ignore[arg-type]


def test_prediction_heads_need_token_ids_that_cover_the_hidden_positions() -> None:
    model = _mtp_model()
    head = model.mtp_head
    assert head is not None
    hidden = torch.randn(1, 5, model.config.hidden_size)
    identity = nn.Identity()
    with pytest.raises(ValueError, match=r"\[batch, sequence\]"):
        head(hidden, torch.zeros(5, dtype=torch.long), model.embed_tokens.weight, identity)
    with pytest.raises(ValueError, match="must cover every hidden position"):
        head(hidden, torch.zeros(1, 4, dtype=torch.long), model.embed_tokens.weight, lambda x: x)
    with pytest.raises(ValueError, match="share a batch size"):
        head(hidden, torch.zeros(2, 5, dtype=torch.long), model.embed_tokens.weight, lambda x: x)


def test_a_depth_deeper_than_the_sequence_predicts_nothing() -> None:
    r"""A depth-``d`` head needs ``length - d - 1`` positions and cannot invent another."""

    model = _mtp_model(depth=2)
    head = model.mtp_head
    assert head is not None
    hidden = torch.randn(1, 1, model.config.hidden_size)
    token_ids = torch.zeros(1, 1, dtype=torch.long)
    identity = nn.Identity()
    with torch.no_grad():
        logits = head(hidden, token_ids, model.embed_tokens.weight, identity)
    assert logits == ()


def test_head_loss_of_nothing_is_none() -> None:
    assert MultiTokenPredictionHead.loss((), torch.zeros(1, 2, dtype=torch.long)) is None


def test_head_loss_rejects_targets_that_do_not_match_its_logits() -> None:
    logits = (torch.randn(1, 3, 16),)
    with pytest.raises(ValueError, match="target length does not match"):
        MultiTokenPredictionHead.loss(logits, torch.zeros(1, 6, dtype=torch.long))


def test_head_loss_rejects_a_mask_aligned_to_a_different_depth() -> None:
    r"""A shared mask cannot describe every depth, so the mismatch must be loud."""

    logits = (torch.randn(1, 3, 16),)
    labels = torch.zeros(1, 5, dtype=torch.long)
    with pytest.raises(ValueError, match="label mask does not match"):
        MultiTokenPredictionHead.loss(logits, labels, [torch.ones(1, 2)])


def test_head_loss_without_masks_is_a_plain_mean() -> None:
    r"""The unmasked branch averages the cross-entropy of that depth itself."""

    torch.manual_seed(SEED)
    logits = (torch.randn(1, 3, 16),)
    labels = torch.randint(0, 16, (1, 5))
    loss = MultiTokenPredictionHead.loss(logits, labels)
    assert loss is not None
    expected = torch.nn.functional.cross_entropy(
        logits[0].reshape(-1, 16), labels[:, 2:].reshape(-1)
    )
    assert torch.allclose(loss, expected)
    masked = MultiTokenPredictionHead.loss(logits, labels, [torch.zeros(1, 3)])
    assert masked is not None and torch.isfinite(masked)


def test_an_empty_chunk_starts_a_fresh_state_when_none_was_supplied() -> None:
    r"""A zero-length prefill chunk must still return a usable cache."""

    torch.manual_seed(SEED)
    config = _config()
    layer = SelectiveStateSpace(config).eval()
    out, cache = layer(torch.zeros(2, 0, config.hidden_size))
    assert out.shape == (2, 0, config.hidden_size)
    state, conv_tail = cache
    assert state.shape == (
        2,
        config.num_attention_heads,
        config.head_dimension,
        config.ssm_state_size,
    )
    assert float(state.abs().sum()) == 0.0
    assert conv_tail.shape == (2, layer.inner_width, config.ssm_conv_width - 1)


def test_a_chunk_shorter_than_the_filter_is_padded_to_one_row_per_token() -> None:
    r"""
    Otherwise a short chunk would return fewer activations than tokens it consumed.

    Index masking doesn't cover the empty case; this test covers a chunk that
    is only shorter than the causal filter window.
    """

    torch.manual_seed(SEED)
    config = _config()
    layer = SelectiveStateSpace(config).eval()
    content = torch.randn(2, layer.inner_width, 4)
    with torch.no_grad():
        convolved, tail = layer._convolve(content, None, 7)
    assert convolved.shape == (2, layer.inner_width, 7)
    assert float(convolved[..., 4:].abs().sum()) == 0.0
    assert tail.shape == (2, layer.inner_width, config.ssm_conv_width - 1)


def test_an_empty_scan_returns_the_state_it_was_given() -> None:
    r"""Looping over 0 chunks must not drop the carried state."""

    torch.manual_seed(SEED)
    config = _config()
    layer = SelectiveStateSpace(config).eval()
    heads, dim = config.num_attention_heads, config.head_dimension
    state = torch.randn(1, heads, dim, config.ssm_state_size)
    empty = torch.zeros(1, heads, 0, dim)
    with torch.no_grad():
        out, carried = layer._scan(
            empty,
            torch.zeros(1, heads, 0),
            torch.zeros(1, heads, 0),
            torch.zeros(1, heads, 0),
            state,
        )
    assert out.shape == (1, heads, 0, dim)
    assert torch.equal(carried, state)


def test_the_state_space_scan_is_a_recurrence_over_the_whole_sequence() -> None:
    r"""
    One pass must equal the per-token scan, with state carried in ahead of time.

    Chunked scanning is a buffer-swap node: a handoff bug between chunks would
    leave the output looking reasonable while the numbers have shifted.
    """

    torch.manual_seed(SEED)
    config = _config()
    layer = SelectiveStateSpace(config).eval()
    generator = torch.Generator().manual_seed(7)
    hidden = torch.randn(1, 100, config.hidden_size, generator=generator)
    with torch.no_grad():
        one_pass, final = layer(hidden)
        state = layer.initial_state(1, hidden.device, hidden.dtype)
        pieces = []
        for index in range(hidden.size(1)):
            piece, state = layer(hidden[:, index : index + 1], past_key_value=state)
            pieces.append(piece)
        stepped = torch.cat(pieces, dim=1)
    assert layer.chunk_size == 64
    assert float((stepped - one_pass).abs().max()) < 1e-4
    for carried, stepped_state in zip(final, state, strict=True):
        assert float((stepped_state - carried).abs().max()) < 1e-4


def test_the_block_dropout_really_drops_its_residual_branch() -> None:
    r"""With full dropout, the block degenerates to its residual, train mode only."""

    torch.manual_seed(SEED)
    config = _config()
    block = StateSpaceBlock(config)
    block.residual_dropout.p = 1.0
    hidden = torch.randn(2, 7, config.hidden_size)
    with torch.no_grad():
        block.train()
        trained = block(hidden)[0]
        block.eval()
        evaluated = block(hidden)[0]
    assert torch.equal(trained, hidden)
    assert not torch.equal(evaluated, hidden)


def test_answer_markers_may_not_contain_each_other() -> None:
    r"""A closing marker swallowing an opening marker makes that section unparseable."""

    with pytest.raises(ValueError, match="answer open/close markers"):
        ReasoningConfig(answer_open="<answer>", answer_close="<answer>x")


def test_a_custom_instruction_is_returned_stripped() -> None:
    config = ReasoningConfig(instruction="  be terse  ")
    assert config.resolved_instruction() == "be terse"
    assert ReasoningConfig(instruction="   ").resolved_instruction() != "   "


def test_trace_and_generation_serialize_every_field() -> None:
    r"""The serving class reads these dicts, so losing a key is a silent error."""

    trace = ReasoningTrace(reasoning="because", answer="42", used_reasoning=True)
    assert trace.to_dict() == {"reasoning": "because", "answer": "42", "used_reasoning": True}

    generation = ReasoningGeneration(
        input_ids=[1, 2], reasoning_ids=[3], answer_ids=[4], full_ids=[1, 2, 3, 4]
    )
    payload = generation.to_dict()
    assert payload["generated_ids"] == [3, 4]
    assert payload["finish_reason"] == "length"
    assert payload["reasoning_exhausted"] is False
    assert payload["marker_ids"] == []
    assert set(payload) == {
        "input_ids",
        "reasoning_ids",
        "answer_ids",
        "full_ids",
        "generated_ids",
        "reasoning_exhausted",
        "finish_reason",
        "marker_ids",
    }


def test_split_rejects_non_text() -> None:
    with pytest.raises(TypeError, match="text must be a string"):
        split_reasoning_text(None)  # type: ignore[arg-type]


def test_an_unterminated_reasoning_span_leaves_everything_after_the_open() -> None:
    r"""Generation that is cut off without a closing marker means the tail is the answer."""

    trace = split_reasoning_text("<reasoning>half a thought")
    assert trace.used_reasoning is True
    assert trace.reasoning == ""
    assert trace.answer == "half a thought"


def test_strip_answer_markers_rejects_non_text() -> None:
    with pytest.raises(TypeError, match="text must be a string"):
        strip_answer_markers(7)  # type: ignore[arg-type]


def test_the_answer_section_is_what_lies_between_the_markers() -> None:
    r"""The markers are the only structure the answer stage is allowed to have."""

    config = ReasoningConfig()
    assert strip_answer_markers("<answer>42</answer>", config) == "42"
    assert strip_answer_markers("pre <answer>42</answer> post", config) == "42"
    assert strip_answer_markers("<answer>unterminated", config) == "unterminated"
    assert strip_answer_markers("42", config) == "42"


def test_build_answer_prompt_requires_two_strings() -> None:
    with pytest.raises(TypeError, match="must be strings"):
        build_answer_prompt("cot", 5)  # type: ignore[arg-type]


def test_build_answer_prompt_does_not_duplicate_a_marker() -> None:
    r"""Once generation has closed the reasoning span, it still keeps exactly one closing marker."""

    once = build_answer_prompt("Q: <reasoning>\n", "done</reasoning>\n<answer>\n")
    assert once.count("</reasoning>") == 1
    assert once.count("<answer>") == 1
    assert once.endswith("\n")

    fresh = build_answer_prompt("Q: <reasoning>\n", "still thinking")
    assert fresh.count("</reasoning>") == 1
    assert fresh.count("<answer>") == 1


class _ConstantTokenizer:
    r"""The smallest thing :func:`encode_marker_ids` accepts."""

    def __init__(self, ids: list[int]) -> None:
        self._ids = ids

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        del text, add_special_tokens
        return list(self._ids)


def test_marker_encoding_needs_a_real_marker() -> None:
    r"""An empty or non-text marker tokenizes to empty and ends the span early."""

    with pytest.raises(ValueError, match="a tokenizer with an encode method"):
        encode_marker_ids(None, "</reasoning>")
    with pytest.raises(ValueError, match="non-empty string"):
        encode_marker_ids(_ConstantTokenizer([1, 2]), "")
    with pytest.raises(ValueError, match="non-empty string"):
        encode_marker_ids(_ConstantTokenizer([1, 2]), 5)  # type: ignore[arg-type]
    assert encode_marker_ids(_ConstantTokenizer([3, 4]), "</reasoning>") == [3, 4]


def test_marker_sequences_must_be_a_sequence_of_sequences() -> None:
    with pytest.raises(TypeError, match="sequence of token id sequences"):
        validate_marker_sequences(5, "endings", 64)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="sequence of token id sequences"):
        validate_marker_sequences("</s>", "endings", 64)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty token id sequences"):
        validate_marker_sequences([()], "endings", 64)
    with pytest.raises(ValueError, match="within the model vocabulary"):
        validate_marker_sequences([[64]], "endings", 64)


def test_marker_ids_must_be_a_sequence() -> None:
    with pytest.raises(TypeError, match="sequence of token ids"):
        validate_marker_ids("</s>", "prefix", 64)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="sequence of token ids"):
        validate_marker_ids(5, "prefix", 64)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="within the model vocabulary"):
        validate_marker_ids([-1], "prefix", 64)
    assert validate_marker_ids([1, 2], "prefix", 64) == [1, 2]


def test_recency_prior_needs_a_positive_head_count() -> None:
    with pytest.raises(ValueError, match="positive number of heads"):
        RecencyPrior(RecencyConfig(), 0)
    with pytest.raises(ValueError, match="positive number of heads"):
        RecencyPrior(RecencyConfig(), True)  # type: ignore[arg-type]


def test_a_frozen_recency_prior_reports_rates_without_a_graph() -> None:
    r"""``trainable=False`` must detach, or the rate stays entangled with the graph."""

    frozen = RecencyPrior(RecencyConfig(trainable=False), 2)
    rates = frozen.rates()
    assert frozen.rate.requires_grad is True
    assert rates.requires_grad is False

    learned = RecencyPrior(RecencyConfig(trainable=True), 2)
    assert learned.rates().requires_grad is True


def test_one_dimensional_positions_are_promoted_to_a_row() -> None:
    prior = RecencyPrior(RecencyConfig(), 2)
    distance = prior.log_distance(torch.arange(4), torch.arange(6))
    assert distance.shape == (1, 4, 6)
    assert float(distance[0].triu(1).abs().sum()) == 0.0
    assert torch.allclose(distance[0, 3, 0], torch.log1p(torch.tensor(3.0)))


def test_a_single_query_row_broadcasts_over_a_batch_of_key_rows() -> None:
    r"""One sequence's positions serve a whole batch of rows."""

    distance = RecencyPrior.log_distance(torch.arange(3), torch.arange(2, 10).expand(4, -1))
    assert distance.shape == (4, 3, 8)
    assert torch.allclose(distance[0], distance[3])


def test_mismatched_position_rows_are_refused() -> None:
    r"""Neither side may be implicitly squeezed out when both are wider."""

    with pytest.raises(ValueError, match="match or broadcast"):
        RecencyPrior.log_distance(torch.zeros(2, 3), torch.zeros(3, 5))


def test_an_unknown_gate_activation_is_refused() -> None:
    with pytest.raises(ValueError, match="unsupported gate activation"):
        activate_gate(torch.zeros(2), "tanh")


def test_residual_scale_needs_a_positive_width() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        ResidualScale(0)
    with pytest.raises(ValueError, match="positive integer"):
        ResidualScale(True)  # type: ignore[arg-type]


def test_reset_returns_the_residual_branch_to_unit_gain() -> None:
    r"""``1 + 0`` is the ordinary residual formula, so a reset block is a no-op."""

    scale = ResidualScale(4)
    with torch.no_grad():
        scale.scale.fill_(3.0)
        hidden = torch.randn(2, 3, 4)
        assert not torch.equal(scale(hidden), hidden)
        scale.reset_parameters()
        assert torch.equal(scale.scale, torch.zeros(4))
        assert torch.equal(scale(hidden), hidden)
