r"""Command-line interface for nexus."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import Any

import yaml

from llm.cli_commands import (
    _benchmark as _benchmark_command,
)
from llm.cli_commands import _cache, _chat, _convert
from llm.cli_commands import (
    _evaluate as _evaluate_command,
)
from llm.cli_commands import (
    _multimodal as _multimodal_command,
)
from llm.cli_commands import (
    _profile as _profile_command,
)
from llm.cli_commands import (
    _serve as _serve_command,
)
from llm.cli_commands import (
    _train as _train_command,
)
from llm.cli_parser import build_parser


def _train(args: Any) -> int:
    return _train_command(args, config_loader=_load_config)


def _evaluate(args: Any) -> int:
    return _evaluate_command(args, config_loader=_load_config)


def _benchmark(args: Any) -> int:
    return _benchmark_command(args, config_loader=_load_config)


def _profile(args: Any) -> int:
    return _profile_command(args, config_loader=_load_config)


def _serve(args: Any) -> int:
    return _serve_command(args, config_loader=_load_config)


def _multimodal(args: Any) -> int:
    return _multimodal_command(args, config_loader=_load_config)


def _load_config(path: str) -> Any:
    from model.config import load_config

    return load_config(path)


def main(argv: Sequence[str] | None = None) -> int:
    r"""Runs a CLI command, reporting expected errors up front without printing a traceback."""

    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "train": _train,
        "cache": _cache,
        "evaluate": _evaluate,
        "benchmark": _benchmark,
        "profile": _profile,
        "convert": _convert,
        "serve": _serve,
        "chat": _chat,
        "multimodal": _multimodal,
    }
    try:
        return handlers[args.command](args)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        NotImplementedError,
        RuntimeError,
        yaml.YAMLError,
    ) as exc:
        print(f"nexus {args.command}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
