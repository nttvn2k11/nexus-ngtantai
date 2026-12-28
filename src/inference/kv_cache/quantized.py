"""Block-quantized KV cache for memory-efficient inference."""

from __future__ import annotations

from inference.kv_cache.quantized_lifecycle import _QuantizedStateMixin


class KVQuantizedCache(_QuantizedStateMixin):
    pass
