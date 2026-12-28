"""Runtime dependency contract of InferenceEngine.

Mixin does not read module ``inference.engine.engine`` directly; they call the methods
of this object. The default implementation is in ``inference.engine.engine`` and looks up
classes/functions in module scope at call time, so monkeypatching and backend replacement
still works without circular imports.
"""

from __future__ import annotations

from typing import Any, Protocol


class EngineDependencies(Protocol):
    def nexus_model(self, config: Any) -> Any: ...

    def paged_kv_cache(self, *args: Any, **kwargs: Any) -> Any: ...

    def quantized_kv_cache(self, *args: Any, **kwargs: Any) -> Any: ...

    def prefix_cache(self, *args: Any, **kwargs: Any) -> Any: ...

    def lookahead_decoder(self, *args: Any, **kwargs: Any) -> Any: ...

    def sample_next_token_tensor(self, logits: Any, temperature: float, top_p: float) -> Any: ...

    def sample_next_token(self, logits: Any, temperature: float, top_p: float) -> Any: ...
