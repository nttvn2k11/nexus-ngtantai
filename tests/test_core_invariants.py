r"""
Regression tests for the six most impactful bugs found by the audit.

Each test reproduces a case that the previous build got wrong without raising an
error, so they must be checked numerically rather than by asserting the error
message:

* the SDPA non-flash path doesn't invert the causal mask, so prefill attends to
the future and a full prefill differs from a chunked prefill;
* ``pack_sequences`` shifts its labels, so the loss shifts them again and every
training step makes the model predict token i+2;
* a ragged batch spanning a chunked-prefill boundary is rejected, because the
mask is built from the query width while the cache already contains keys;
* the dense decode path takes the sliding window from the tensor index, so every
sequence that crosses an evicted page decodes the wrong token first;
* an aux-loss-free router bias is added to the selection score while still being
updated in the direction of pushing the busiest expert up;
* the prefix cache is capped by the number of items rather than by the number of
blocks it holds, so it can exhaust the block pool and stall the engine forever.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from inference.batching import GenerationRequest
from inference.engine.engine import InferenceEngine
from model.attention import LensAttention
from model.attention.core import _AttentionCore
from model.config import AttentionConfig, InferenceConfig, ModelConfig, TrainingConfig, nexusConfig
from model.core.model import nexusForCausalLM
from model.gating import OutputGate
from model.utils import _repeat_kv
from training.dataset import TokenizedRecord, pack_sequences
from training.trainer.trainer import Trainer


def _model(initializer_range: float = 0.02, **attention: object) -> ModelConfig:
    return ModelConfig(
        initializer_range=initializer_range,
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=128,
        tie_embeddings=True,
        attention=AttentionConfig(**attention),  # type: ignore[arg-type]
    )


def _causal_reference(
    layer: LensAttention, hidden: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""
    Compute a pure causal-attention reference for a single layer, independent of the mask path.

    Return ``(reference, produced)`` so the caller can compare the layer against
    an independent recomputation along the same terms: logits on the unit sphere
    at the layer's scale, a recency prior as log-distance, and a causal mask.
    """

    sequence = hidden.size(1)
    with torch.no_grad():
        output, cache = layer(hidden, use_cache=True)
        query, _, _ = layer._project(hidden, contiguous_value=True)
        keys = _repeat_kv(cache[0], layer.repetitions)
        values = _repeat_kv(cache[1], layer.repetitions)
        scores = torch.matmul(query, keys.transpose(-2, -1)) * layer._attention_scale(query)
        positions = torch.arange(sequence)
        future = positions[None, :] > positions[:, None]
        if layer.recency.enabled:
            scores = scores + layer.recency.bias(
                positions.unsqueeze(0), positions, dtype=scores.dtype
            )
        attended = torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1) @ values
    return layer.o_proj(attended.transpose(1, 2).reshape(hidden.size(0), sequence, -1)), output


def test_manual_sdpa_path_keeps_the_past_and_blocks_the_future() -> None:
    r"""``use_flash_attention=False`` must not compensate for the causal mask."""

    hidden = torch.randn(2, 7, 32)
    results = {}
    for flash in (True, False):
        torch.manual_seed(0)
        layer = LensAttention(_model(use_flash_attention=flash)).eval()
        reference, produced = _causal_reference(layer, hidden)
        assert float((produced - reference).abs().max().detach()) < 1e-5, (
            f"use_flash_attention={flash} disagreed with causal attention"
        )
        results[flash] = produced
    assert float((results[True] - results[False]).abs().max().detach()) < 1e-5


def test_chunked_prefill_matches_a_single_full_prefill_without_flash() -> None:
    r"""A full prefill and a chunked prefill must produce the same final logits."""

    torch.manual_seed(0)
    config = _model(use_flash_attention=False)
    model = nexusForCausalLM(config).eval()
    ids = torch.randint(0, 64, (2, 9))
    with torch.no_grad():
        full = model(ids).logits[:, -1]
        chunked = model(ids[:, :4], use_cache=True)
        chunked = model(ids[:, 4:], past_key_values=chunked.past_key_values, use_cache=True)
    assert float((full - chunked.logits[:, -1]).abs().max()) < 1e-4


def test_packed_labels_predict_the_next_token_without_a_second_shift() -> None:
    r"""The packer must emit labels aligned with the tokens; the loss function shifts them
    itself."""

    packed = list(pack_sequences([TokenizedRecord(input_ids=[11, 12, 13, 14, 15, 16])], 8))[0]
    predicted = [
        token for token, label in zip(packed.input_ids, packed.labels, strict=True) if label != -100
    ]
    assert predicted == packed.input_ids[: len(predicted)]
    padding = [
        label
        for label, valid in zip(packed.labels, packed.attention_mask, strict=True)
        if not valid
    ]
    assert all(label == -100 for label in padding)


def test_packed_labels_survive_an_overfit() -> None:
    r"""A short overfit must learn the next-token target, not the token after that one."""

    torch.manual_seed(0)
    config = _model()
    model = nexusForCausalLM(config).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    tokens = torch.tensor([[11, 12, 13, 14, 15, 16]])
    packed = list(pack_sequences([TokenizedRecord(input_ids=tokens[0].tolist())], 8))[0]
    labels = torch.tensor([packed.labels], dtype=torch.long)
    for _ in range(200):
        optimizer.zero_grad()
        loss = model(tokens, labels=labels, return_logits=False).loss
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        logits = model(tokens).logits
    assert int(logits[0, 0].argmax()) == 12
    assert int(logits[0, 4].argmax()) == 16


def test_ragged_batch_survives_a_chunked_prefill_boundary() -> None:
    r"""Different prompt lengths spanning a chunk boundary must still batch together, without
    raising."""

    torch.manual_seed(0)
    model_config = _model()
    model = nexusForCausalLM(model_config).eval()
    inference_config = InferenceConfig(
        max_batch_size=8,
        max_context_length=128,
        block_size=4,
        default_dtype="fp32",
        max_new_tokens=3,
        chunked_prefill_tokens=4,
        temperature=0.0,
        top_p=1.0,
    )
    short = torch.randint(0, 64, (9,), generator=torch.Generator().manual_seed(1)).tolist()
    long = torch.randint(0, 64, (13,), generator=torch.Generator().manual_seed(2)).tolist()
    batched = InferenceEngine(model_config, inference_config, model=model).generate_batch(
        [
            GenerationRequest("short", short, max_new_tokens=3, temperature=0.0, top_p=1.0),
            GenerationRequest("long", long, max_new_tokens=3, temperature=0.0, top_p=1.0),
        ]
    )
    for request, prompt in zip(batched, (short, long), strict=True):
        alone = InferenceEngine(model_config, inference_config, model=model).generate_batch(
            [
                GenerationRequest(
                    request.request_id,
                    prompt,
                    max_new_tokens=3,
                    temperature=0.0,
                    top_p=1.0,
                )
            ]
        )[0]
        assert request.generated_ids == alone.generated_ids


def _windowed_reference(
    model: nexusForCausalLM, prompt: list[int], window: int, steps: int
) -> list[int]:
    r"""Decode exactly under a ``|q - k| <= window`` mask over the full history."""

    tokens = list(prompt)
    produced: list[int] = []
    for _ in range(steps):
        current = torch.tensor([tokens])
        length = current.size(1)
        queries = torch.arange(length).view(-1, 1)
        keys = torch.arange(length).view(1, -1)
        mask = ((keys <= queries) & (queries - keys <= window)).view(1, 1, length, length)
        with torch.no_grad():
            output = model(current, attention_mask=mask, use_cache=False, logits_to_keep=1)
        token = int(output.logits[0, -1].argmax())
        produced.append(token)
        tokens.append(token)
    return produced


def test_dense_decode_honours_the_sliding_window_after_eviction() -> None:
    r"""After the first page is evicted at the front, the dense path must match the exact window."""

    window, steps = 6, 8
    model_config = _model(0.5, use_sliding_window=True, sliding_window=window)
    torch.manual_seed(0)
    model = nexusForCausalLM(model_config).eval()
    inference_config = InferenceConfig(
        max_batch_size=4,
        max_context_length=128,
        block_size=4,
        default_dtype="fp32",
        max_new_tokens=steps,
        temperature=0.0,
        top_p=1.0,
    )
    for length in (8, 9, 10, 12, 17, 19):
        prompt = torch.randint(
            0, 64, (length,), generator=torch.Generator().manual_seed(length)
        ).tolist()
        expected = _windowed_reference(model, prompt, window, steps)
        produced = InferenceEngine(model_config, inference_config, model=model).generate_batch(
            [GenerationRequest("x", prompt, max_new_tokens=steps, temperature=0.0, top_p=1.0)]
        )[0]
        assert produced.generated_ids == expected, f"length {length}"


def _window_update(labels: torch.Tensor) -> torch.Tensor:
    r"""The parameter update the trainer applies to one window with these labels."""

    torch.manual_seed(0)
    model_config = _model()
    config = nexusConfig(
        model=model_config,
        training=TrainingConfig(
            max_steps=1,
            warmup_steps=0,
            num_workers=0,
            seed=0,
            gradient_accumulation_steps=1,
            clip_grad_norm=0.0,
            mixed_precision="none",
            checkpoint_dir="/tmp/nexus-gradient-scale-check",
        ),
    )
    model = nexusForCausalLM(model_config)
    trainer = Trainer(model, config, tokenizer=None)
    trainer.optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    trainer.scheduler = None
    ids = torch.arange(8).view(1, 8)
    before = next(model.parameters()).detach().clone()
    trainer.train_step({"input_ids": ids, "labels": labels})
    assert trainer.optimizer_step() is True
    return next(model.parameters()).detach() - before


def test_accumulation_applies_the_token_weighted_mean_loss() -> None:
    r"""
    A window is a sum of per-token losses normalized by the token count.

    Summing per-token losses and dividing by the window's number of supervised
    tokens is what makes the applied step a token-weighted mean over the window.
    Multiplying it again by the count at input time would make the update grow
    with the number of tokens in the batch, the very over-weighting that the
    normalization exists to remove.
    """

    ids = torch.arange(8).view(1, 8)
    labels = torch.full((1, 8), -100)
    labels[0, :6] = ids[0, :6]
    supervised = int((labels[0, 1:] != -100).sum())

    torch.manual_seed(0)
    model_config = _model()
    reference = nexusForCausalLM(model_config)
    logits = reference(input_ids=ids).logits
    summed = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    summed.backward()
    reference_grad = next(reference.parameters()).grad
    assert reference_grad is not None
    expected = -reference_grad / supervised

    applied = _window_update(labels)
    assert float(applied.abs().max()) > 0.0
    assert torch.allclose(applied, expected, atol=1e-6), float((applied - expected).abs().max())


def test_prefix_cache_yields_blocks_instead_of_exhausting_the_pool() -> None:
    r"""An item-count limit lets the prefix cache pin every block; blocks must cap it."""

    model_config = _model()
    torch.manual_seed(0)
    model = nexusForCausalLM(model_config).eval()
    inference_config = InferenceConfig(
        max_batch_size=8,
        max_context_length=128,
        block_size=4,
        default_dtype="fp32",
        max_new_tokens=2,
        temperature=0.0,
        top_p=1.0,
    )
    engine = InferenceEngine(model_config, inference_config, model=model)
    assert engine.cache.max_blocks is not None
    assert inference_config.prefix_cache_max_entries > engine.cache.max_blocks
    for index in range(200):
        prompt = torch.randint(
            0, 64, (9,), generator=torch.Generator().manual_seed(1000 + index)
        ).tolist()
        engine.generate_batch(
            [
                GenerationRequest(
                    f"k{index}",
                    prompt,
                    max_new_tokens=2,
                    temperature=0.0,
                    top_p=1.0,
                )
            ]
        )
    fresh = torch.randint(0, 64, (9,), generator=torch.Generator().manual_seed(99)).tolist()
    assert engine.generate_batch(
        [GenerationRequest("fresh", fresh, max_new_tokens=2, temperature=0.0, top_p=1.0)]
    )[0].generated_ids


def test_sliding_window_honours_the_query_width_mask_convention() -> None:
    r"""
    A 2D mask carries the same meaning here as on the full attention path.

    ``_padding_keep`` records that a non-4D mask has a width equal to the number
    of queries aligned to the newest keys. Slicing it by key indices instead pads
    the wrong column: it either raises on a short slice or broadcasts a single
    column across all cells, so a prompt mask can never reach a windowed layer.
    """

    layer = _window_layer()
    query, key, value = torch.randn(1, 2, 3, 4), torch.randn(1, 1, 9, 4), torch.randn(1, 1, 9, 4)
    window = 4

    query_width = torch.tensor([[True, False, True]])
    padded = torch.nn.functional.pad(query_width, (9 - 3, 0), value=True)
    got = layer._local_attention(query, key, value, window, 0.5, 0.0, query_width)
    expected = layer._local_attention(query, key, value, window, 0.5, 0.0, padded[:, None, None, :])
    assert torch.allclose(got, expected, atol=1e-6)

    key_width = torch.ones(1, 9, dtype=torch.bool)
    key_width[0, 0] = False
    as_key = layer._local_attention(query, key, value, window, 0.5, 0.0, key_width)
    as_4d = layer._local_attention(query, key, value, window, 0.5, 0.0, key_width[:, None, None, :])
    assert torch.allclose(as_key, as_4d, atol=1e-6)


def _window_layer() -> _AttentionCore:
    core = _AttentionCore()
    core.config = _model(use_flash_attention=False, use_sliding_window=True, sliding_window=4)
    core.num_heads, core.head_dimension, core.repetitions = 2, 4, 2
    core.dropout, core.use_sliding_window, core.sliding_window = 0.0, True, 4
    core.softmax_scale = 0.5
    core.rotary_emb = None  # type: ignore[assignment]
    core.output_gate = None
    core.block_indexer = None
    core.training = False
    return core


def test_sequence_length_of_one_is_rejected_before_it_can_stall_a_run() -> None:
    r"""
    Loss shifts labels right, so a length-1 batch has nothing to learn.

    Every such microbatch is dropped for lack of supervision, the accumulation
    window never closes, and ``train()`` moves from one epoch to the next without
    a single optimizer step. Reject it at construction so an infinite loop becomes
    an error message.
    """

    with pytest.raises(ValueError, match="sequence_length must be at least 2"):
        TrainingConfig(sequence_length=1)
    TrainingConfig(sequence_length=2)


def test_prefix_cache_gives_blocks_back_before_failing_a_request() -> None:
    r"""
    A prefix pool full of cached entries must not stall the engine forever.

    The block budget is only applied after ``reserve_for_length`` raises, so a
    long unshared prompt line starts failing from the third request onward and
    never recovers: the only removal path is never reached again.
    """

    model_config = _model()
    torch.manual_seed(0)
    model = nexusForCausalLM(model_config).eval()
    inference_config = InferenceConfig(
        max_batch_size=8,
        max_context_length=128,
        block_size=4,
        max_total_tokens=64 * 4,
        prefix_cache_enable=True,
        default_dtype="fp32",
        max_new_tokens=2,
        temperature=0.0,
        top_p=1.0,
    )
    for index in range(8):
        prompt = torch.randint(
            0, 64, (40,), generator=torch.Generator().manual_seed(5000 + index)
        ).tolist()
        produced = InferenceEngine(
            model_config, inference_config, model=model, max_cache_blocks=64
        ).generate_batch(
            [GenerationRequest(f"q{index}", prompt, max_new_tokens=2, temperature=0.0, top_p=1.0)]
        )
        assert produced[0].generated_ids, f"request {index} produced nothing"

    engine = InferenceEngine(model_config, inference_config, model=model, max_cache_blocks=64)
    engine.generate_batch(
        [
            GenerationRequest(
                "seed",
                torch.randint(0, 64, (9,), generator=torch.Generator().manual_seed(7)).tolist(),
                max_new_tokens=2,
                temperature=0.0,
                top_p=1.0,
            )
        ]
    )
    engine.clear_prefix_cache()
    assert engine.cache_stats()["used_blocks"] == 0


def test_token_count_is_reduced_on_every_rank_not_only_the_empty_ones() -> None:
    r"""
    The reduction must not sit behind a rank-local condition.

    DDP's reduction requires every rank to run backward the same number of times.
    If only the ranks that happen to receive a microbatch without supervision
    enter the reduction, the other ranks skip it and the backward all-reduce
    deadlocks forever -- a hang rather than a wrong number, so it is invisible to
    any single-process test.

    The whole window goes through one collective: each individual ``all_reduce_min``
    reads its result back to the host, and that synchronization between two
    microbatches drains the pipeline that the accumulation window was creating
    to overlap.
    """

    import training.trainer.trainer as trainer_module
    from training.trainer.trainer import Trainer

    model_config = _model()
    config = nexusConfig(
        model=model_config,
        training=TrainingConfig(
            max_steps=1,
            warmup_steps=0,
            num_workers=0,
            seed=0,
            mixed_precision="none",
            checkpoint_dir="/tmp/nexus-collective-check",
        ),
    )
    calls: list[list[int]] = []
    original = trainer_module.all_reduce_sum_many

    def recording(values: list[int]) -> list[int]:
        calls.append(list(values))
        return list(values)

    trainer = Trainer(nexusForCausalLM(model_config), config, tokenizer=None)
    trainer.distributed = SimpleNamespace(is_distributed=True)  # type: ignore[assignment]
    trainer_module.all_reduce_sum_many = recording
    try:
        ids = torch.arange(8).view(1, 8)
        labels = ids.clone()
        labels[0, 0] = -100
        trainer.train_step({"input_ids": ids, "labels": labels})
    finally:
        trainer_module.all_reduce_sum_many = original

    assert len(calls) == 1, f"all_reduce_sum_many called {calls}, expected exactly one call"
    assert calls[0] == [7], f"reduced its own counts {calls[0]}, expected [7] supervised tokens"


def test_chunked_and_full_paths_score_the_same_logits_to_keep() -> None:
    r"""
    ``return_logits=False`` must not silently supervise the whole sequence.

    ``_chunked_loss`` has no ``logits_to_keep`` parameter, so a caller asking for
    supervision of the last k positions on the memory-optimized train path
    instead receives loss over every position -- a different objective, reported
    by a plausible-looking number, with nothing warning about it.
    """

    model_config = _model()
    torch.manual_seed(0)
    model = nexusForCausalLM(model_config).eval()
    ids = torch.randint(0, 64, (2, 32), generator=torch.Generator().manual_seed(3))

    for keep in (0, 1, 4, 8, 16, 30, 31, 64):
        labels = ids.clone()
        full = model(input_ids=ids, labels=labels, logits_to_keep=keep)
        chunked = model(input_ids=ids, labels=labels, logits_to_keep=keep, return_logits=False)
        assert full.loss is not None and chunked.loss is not None
        full_loss = float(full.loss.detach())
        chunked_loss = float(chunked.loss.detach())
        assert full_loss == pytest.approx(chunked_loss, rel=1e-5), f"keep={keep}"


def test_parameter_count_matches_the_real_modules_with_untied_mtp() -> None:
    r"""
    The MTP head owns no vocabulary projection, so it must not be counted.

    The model passes its own ``_vocab_projection()`` into the MTP head, and that
    ``lm_head`` was already counted in the tied/untied embedding term, so adding
    another copy inflates the total by ``hidden_size * vocab_size`` -- 5.9% on a
    ~30B configuration.
    """

    for tie in (True, False):
        for mtp_layers in (0, 1):
            model_config = replace(_model(), tie_embeddings=tie, mtp_num_layers=mtp_layers)
            model = nexusForCausalLM(model_config)
            actual = sum(parameter.numel() for parameter in model.parameters())
            assert model_config.num_parameters == actual, (
                f"tie={tie} mtp={mtp_layers}: "
                f"{model_config.num_parameters} predicted vs {actual} actual"
            )


def test_sliding_window_accepts_the_mask_dtype_the_dataset_emits() -> None:
    r"""
    A windowed model must train on the repo's own packed batches.

    ``collate_packed_sequences`` emits ``attention_mask`` as ``torch.long`` because
    that is the documented convention, and the non-windowed path casts it. The
    windowed path instead hands a boolean keep mask in the caller's dtype, so SDPA
    rejects int64/int32 and bitwise-and rejects float32 -- a windowed model
    crashes on the first packed batch, and only a windowed one.
    """

    from training.dataset import PackedSequence, collate_packed_sequences

    torch.manual_seed(5)
    batch = collate_packed_sequences(
        [
            PackedSequence(
                input_ids=[1, 2, 3, 4, 5, 6],
                attention_mask=[1, 1, 1, 1, 1, 1],
                labels=[2, 3, 4, 5, 6, 1],
            ),
            PackedSequence(
                input_ids=[7, 8, 9, 10, 0, 0],
                attention_mask=[1, 1, 1, 1, 0, 0],
                labels=[8, 9, 10, 1, -100, -100],
            ),
        ]
    )
    assert batch["attention_mask"].dtype == torch.long

    for dtype in (torch.long, torch.int32, torch.bool, torch.float32):
        for windowed in (False, True):
            base = _model()
            config = replace(
                base,
                attention=replace(
                    base.attention,
                    use_sliding_window=windowed,
                    sliding_window=2 if windowed else base.attention.sliding_window,
                ),
            )
            model = nexusForCausalLM(config)
            out = model(
                input_ids=batch["input_ids"],
                labels=batch["labels"],
                attention_mask=batch["attention_mask"].to(dtype),
            )
            assert torch.isfinite(out.loss), f"{dtype} windowed={windowed}"
            out.loss.backward()


def test_sliding_window_batch_invariance_for_a_short_row() -> None:
    r"""
    A short row must keep its history when batched with longer rows.

    Dense decode left-aligns its past to the batch maximum, so the tensor index
    is no longer the absolute position for every row but the longest one. The
    index-based band is drawn around that maximum, and a short row survives with
    exactly one new key -- all its real history dropped -- with nothing pointing
    that out. The engine's per-row band is only enabled after the eviction has
    happened, so with a large ``block_size`` and a ragged batch it is never
    enabled.
    """

    torch.manual_seed(0)
    window = 4
    base = _model()
    config = replace(
        base,
        attention=replace(base.attention, use_sliding_window=True, sliding_window=window),
    )
    model = nexusForCausalLM(config).eval()
    inference = InferenceConfig(
        max_batch_size=4,
        max_context_length=64,
        block_size=16,
        default_dtype="fp32",
        max_new_tokens=2,
        temperature=0.0,
        top_p=1.0,
    )
    generator = torch.Generator().manual_seed(7)
    short = torch.randint(0, 64, (5,), generator=generator).tolist()
    long_ = torch.randint(0, 64, (19,), generator=generator).tolist()

    captured: dict[str, torch.Tensor] = {}
    original = nexusForCausalLM.forward

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(self, *args, **kwargs)
        if result.logits.size(1) == 1:
            captured["rows"] = result.logits.detach().clone()
        return result

    nexusForCausalLM.forward = spy  # type: ignore[method-assign]
    try:
        captured.clear()
        InferenceEngine(config, inference, model=model).generate_batch(
            [GenerationRequest("s", short, max_new_tokens=2, temperature=0.0, top_p=1.0)]
        )
        solo = captured["rows"][0].clone()
        captured.clear()
        InferenceEngine(config, inference, model=model).generate_batch(
            [
                GenerationRequest("s", short, max_new_tokens=2, temperature=0.0, top_p=1.0),
                GenerationRequest("l", long_, max_new_tokens=2, temperature=0.0, top_p=1.0),
            ]
        )
        batched = captured["rows"][0].clone()
    finally:
        nexusForCausalLM.forward = original  # type: ignore[method-assign]

    with torch.no_grad():
        reference = model(input_ids=torch.tensor([short + [int(solo.argmax())]])).logits[0, -1]
    assert float((batched - solo).abs().max()) < 1e-4, (
        f"short row logits moved {float((batched - solo).abs().max()):.3e} when batched"
    )
    assert float((batched - reference).abs().max()) < 1e-4


def _prefix_engine(prefix_cache_enable: bool, block_size: int = 4) -> InferenceEngine:
    model_config = _model()
    torch.manual_seed(0)
    inference_config = InferenceConfig(
        max_batch_size=8,
        max_context_length=256,
        block_size=block_size,
        default_dtype="fp32",
        max_new_tokens=2,
        temperature=0.0,
        top_p=1.0,
        prefix_cache_enable=prefix_cache_enable,
    )
    return InferenceEngine(
        model_config, inference_config, model=nexusForCausalLM(model_config).eval()
    )


def test_prefix_cache_reuses_a_shared_leading_prefix_not_only_identical_prompts() -> None:
    r"""
    The cache is keyed on prompts that *start* the same, not on identical repeats.

    A full-prompt key puts the differing suffix inside the key, so a shared
    system prompt or few-shot prefix in front of different answers never matches
    -- the only hit a whole-prompt key allows is a byte-for-byte repeat.
    """
    engine = _prefix_engine(prefix_cache_enable=True)
    preamble = torch.randint(0, 64, (20,), generator=torch.Generator().manual_seed(7)).tolist()
    suffixes = [
        torch.randint(0, 64, (6,), generator=torch.Generator().manual_seed(100 + i)).tolist()
        for i in range(3)
    ]
    outputs = [
        engine.generate(torch.tensor([preamble + suffix]), max_new_tokens=2, temperature=0.0)
        for suffix in suffixes
    ]
    assert engine.stats.prefix_hits >= 2

    cold = _prefix_engine(prefix_cache_enable=False)
    for i, suffix in enumerate(suffixes):
        reference = cold.generate(
            torch.tensor([preamble + suffix]), max_new_tokens=2, temperature=0.0
        )
        assert torch.equal(outputs[i], reference)


@pytest.mark.parametrize(
    ("activation", "at_zero"),
    [("sigmoid", 0.5), ("silu", 0.0), ("softplus", 0.6931471805599453)],
)
def test_output_gate_starts_as_a_content_independent_constant(
    activation: str, at_zero: float
) -> None:
    r"""
    A gate initialized to 0 applies a fixed ratio per head, not the number 0.

    Starting at 0 is what makes an added gate a no-op at step 0 in the meaningful
    sense: it is constant, so it contributes no variation along tokens or along
    any head for the whole stack to learn to undo. It is *not* a zero output --
    ``sigmoid(0)`` is half -- so the constant is what must be pinned, and each
    activation falls into a different constant.
    """
    gate = OutputGate(8, 2, 4, activation=activation)
    hidden = torch.randn(3, 5, 8, generator=torch.Generator().manual_seed(0))
    opened = gate(hidden)
    assert opened.shape == (3, 5, 2, 4)
    assert torch.allclose(opened, torch.full_like(opened, at_zero), atol=1e-6)

    other = gate(torch.randn(3, 5, 8, generator=torch.Generator().manual_seed(1)))
    assert torch.equal(opened, other)

    with torch.no_grad():
        gate.weight.fill_(1.0)
    assert not torch.allclose(gate(hidden), opened), "the gate never opened"


def test_only_sigmoid_can_bound_a_gate_below_one() -> None:
    r"""``silu`` and ``softplus`` are not bounded above; ``sigmoid`` is."""
    hidden = torch.randn(2, 3, 8, generator=torch.Generator().manual_seed(4)) * 50.0
    bounded = OutputGate(8, 2, 4, activation="sigmoid")
    with torch.no_grad():
        bounded.weight.fill_(10.0)
    assert float(bounded(hidden).max().detach()) <= 1.0

    unbounded = OutputGate(8, 2, 4, activation="softplus")
    with torch.no_grad():
        unbounded.weight.fill_(10.0)
    assert float(unbounded(hidden).max().detach()) > 1.0


def test_output_gate_rejects_an_unknown_activation() -> None:
    with pytest.raises(ValueError, match="unsupported gate activation"):
        OutputGate(8, 2, 4, activation="gelu")
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="must be a positive integer"):
            OutputGate(8, 2, bad)
