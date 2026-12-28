# Nexus Source Layout

This document is a map for reading and extending the repository. The architecture
diagrams live in [architecture.md](architecture.md); the architecture specification
(locations, guarantees, measurement status) lives in
[architecture_specification.md](architecture_specification.md). This document only
covers how the source code is organized.

## 1. Directory Diagram

```text
configs/            User-provided YAML configurations
docs/               Architecture specs, documentation, and this document
nexus/              Model checkpoint config.json / YAML (data, not a package)
src/                Distribution source, following the src layout
  llm/              CLI entry point (nexus): parser, commands, __main__
  model/            Network architecture: config, attention, MoE, SSM, MTP, multimodal, video
  training/         Training: trainer, dataset, checkpoint, tokenizer, distributed
    accelerator/    Speed presets, compilation, autotune, throughput measurements
    dataset/        Records, filtering/deduplication, sequence packing
    fast_tune/      High-speed LoRA/optimizer fine-tuning
    knowledge_to_param/  AlphaEdit / null-space LoRA style weight editing
  inference/        Inference: engine, batching, prefix cache, speculative, lookahead
    kv_cache/       PagedKVCache, KVQuantizedCache, attention streaming, codecs
  evaluation/       Evaluation suites: reasoning, coding, long-context, agent, perplexity
  tools/            Operational tools: GGUF/HF conversion, surgery, benchmark, report, profile
scripts/            One-off data/GGUF scripts, not part of the distribution
tests/              pytest test suite
model-nexus/        Independent Rust engine + GGUF (not a Python package)
```

## 2. Dependency Layers

Dependencies flow in one direction, with no cyclic imports between packages:

```text
model  ←  training  ←  llm
       ←  inference ←  llm
       ←  evaluation
tools / scripts are only callers of the packages above; no package imports them back
```

The packages keep their import names (`model`, `training`, `inference`, `evaluation`,
`llm`, `tools`) but physically live under `src/`; when the `nexus` distribution is
installed, they are its subpackages. `scripts/` at the root is not part of the
distribution and only adds `src` to `sys.path` to import the packages above.

- `src/model/` is the leaf: it depends only on external libraries (`torch`, ...) and
  does not import `src/training`, `src/inference`, `src/evaluation`, or `src/llm`.
- `src/training/`, `src/inference/`, and `src/evaluation/` import only `src/model/`.
- `src/llm/` is the wiring layer that assembles everything for end users through the CLI.
- `src/inference/quantization.py` contains `nn.Linear` replacement layers (INT4/INT8);
  the module does not depend backward on `engine.py`.

## 3. Module Organization Conventions

1. **Public surface goes through `__init__.py`.** Each subpackage (`model.attention`,
   `model.config`, `model.multimodal`, `training.accelerator`, `training.dataset`,
   `training.fast_tune`, `training.knowledge_to_param`, `inference.kv_cache`, ...)
   lists its public names in `__all__`. Names starting with `_` are internal; to use
   them, import directly from the defining module, not from the parent package.
2. **One module does one job.** The file name states the responsibility; the first
   docstring line summarizes it. Do not re-export old names between modules under
   conflicting aliases (the same name via `as`) to preserve ambiguous compatibility.
3. **Large classes are split into responsibility mixins.** `nexusForCausalLM`,
   `MoEMLP`, `InferenceEngine`, `PagedKVCache`, `KVQuantizedCache`, and `Trainer`
   combine many small mixins (forward, decode, checkpoint, schedule, ...). Mixins do
   not import their parent class; they work through attributes/methods provided by
   the composed class.
4. **`*_state.py` files are type declarations.** Each `*_state.py` lists the
   attributes that mixins of the same class share so mypy can check mixin bodies.
   The state class's `__getattr__` returns `Any` for cross-mixin access and defers
   to `nn.Module.__getattr__` when appropriate; it contains no logic.
5. **`*_deps.py` files are dependency contracts (Protocols).** Trainer and
   InferenceEngine receive dependencies through separate objects instead of circular
   imports, while preserving the ability to monkeypatch module-level names in tests.
6. **No "magic" code at module scope.** Do not rewrite a module's `__class__` or
   overwrite `sys.modules`; tunable constants (for example
   `_PAGE_PLAN_CACHE_MAX_ELEMENTS`) are read through the function/module that defines
   them, and tests patch that exact location (`inference.kv_cache.constants`).

## 4. Location of Main Components

| Component | Location |
| --- | --- |
| Model configuration | `src/model/config/model_config.py`, `src/model/config/component_configs.py`, `src/model/config/runtime_config.py` |
| Attention (lens, MLA, block, mask/kernel) | `src/model/attention/` |
| MoE (router, dispatch, expert) | `src/model/moe.py`, `src/model/moe_routing.py`, `src/model/moe_dispatch.py`, `src/model/moe_expert.py` |
| Sparse attention | `src/model/sparse.py` |
| SSM, MTP, CED | `src/model/ssm.py`, `src/model/mtp.py`, `src/model/layers.py` |
| Multimodal, video | `src/model/multimodal/`, `src/model/video.py` |
| Weight loading/serialization | `src/model/loading.py` |
| Trainer and mixins | `src/training/trainer.py` + `src/training/trainer_*.py` |
| Data | `src/training/dataset/records.py`, `src/training/dataset/packing.py` |
| Checkpoints | `src/training/checkpoint.py`, `src/training/checkpoint_metadata.py` |
| Tokenizer | `src/training/tokenizer_core.py`, `src/training/tokenizer.py` |
| Training acceleration | `src/training/accelerator/` |
| Inference engine | `src/inference/engine.py` + `src/inference/engine_*.py` |
| KV cache | `src/inference/kv_cache/paged*.py`, `quantized*.py`, `streaming.py`, `constants.py` |
| Weight quantization | `src/inference/quantization.py` |
| HTTP server | `src/inference/server.py`, `server_support.py`, `server_utils.py` |
| CLI | `src/llm/cli.py`, `src/llm/cli_parser.py`, `src/llm/cli_commands.py` |
| Operational tools | `src/tools/` (e.g. `src/tools/kv_cache_eval.py`, `src/tools/memory_report.py`) |

## 5. Adding a New Feature

1. Put architecture code in the corresponding `src/model/` package; when adding
   configuration, add a field to the dataclass in `src/model/config/` plus a check
   in `__post_init__`.
2. If the component is large, split it into responsibility mixins and update the
   corresponding `*_state.py` file instead of bloating the composed class.
3. If it is an operational utility, put it in `src/tools/` and keep it read-only or
   measurement-only, without importing upward from core packages.
4. Add tests under `tests/` and run:

```bash
ruff check .
mypy
pytest
```

## 6. Measurement Conventions

Every results table in `docs/` and `README.md` uses exactly one of the three labels
`BENCHMARKED`, `ESTIMATED`, and `NOT MEASURED`, as described in
[architecture_specification.md](architecture_specification.md). `tests/test_docs.py`
checks that no results cell is left without a label.

## 7. Quality Gates

Before finishing any change:

```bash
ruff format --check .
ruff check .
mypy
pytest
```

`ruff format` keeps a consistent style (line-length 100), `ruff check` catches import
and lint errors, `mypy` checks annotations, and `pytest` runs the suite. All
configuration lives in `pyproject.toml`; source code lives only under `src/`, while
`tests/` and `scripts/` remain outside the distribution.