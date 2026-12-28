"""Single ChatML renderer for the whole repo.

Every place that rolls its own (``tools/build_vi_math_mix.py``,
``tools/fetch_vietnamese_corpus.py``, ``llm/cli.py``, ``training/dataset/packing.py``)
risks making the training-time and inference-time sequences diverge by just a
differing newline. A single renderer keeps them from ever diverging.
"""

from __future__ import annotations

from collections.abc import Iterable

CHATML_START = "<|im_start|>"

CHATML_END = "<|im_end|>"

CHATML_SYSTEM = "You are an AI assistant."


def render_chatml(
    turns: Iterable[tuple[str, str]],
    system: str = CHATML_SYSTEM,
) -> str:
    """Render a chat into a ChatML string with a shared system prompt."""
    parts = [f"{CHATML_START}system\n{system}{CHATML_END}\n"]

    for role, content in turns:
        parts.append(f"{CHATML_START}{role}\n{content}{CHATML_END}\n")

    return "".join(parts)
