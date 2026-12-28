"""Declare shared state used across nexusForCausalLM mixins."""

from __future__ import annotations

from typing import Any


class _ModelState:
    def __getattr__(self, name: str) -> Any:
        """Return ``Any`` for other mixin attributes/methods and forward to the next class.

        Mixins are composed into a complete class at runtime, so each mixin can
        call attributes of other mixins that mypy cannot see; at the same time,
        ``nn.Module.__getattr__`` (if present in the MRO) must still receive the
        query so parameters, buffers, and submodules keep working.
        """

        parent = getattr(super(), "__getattr__", None)
        if parent is None:
            raise AttributeError(name)
        return parent(name)

    config: Any
    embed_tokens: Any
    lm_head: Any
    mtp_head: Any
    norm: Any
    transformer: Any
