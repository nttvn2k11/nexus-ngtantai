"""Python UI/CLI bridge to the native Rust `nexus_rs` PyO3 extension.

Build the extension with:
    cd nexus-py && maturin develop --release
    # Optional GGUF inference engine feature:
    cd nexus-py && maturin develop --release --features engine
"""

from __future__ import annotations

from typing import Any

try:
    import nexus_rs as _nexus_rs
except ImportError:  # pragma: no cover - depends on native build
    _nexus_rs = None


def is_available() -> bool:
    """Return True if the compiled `nexus_rs` Rust extension is importable."""
    return _nexus_rs is not None


def get_backend() -> Any:
    """Return the `nexus_rs` module or raise a helpful ImportError."""
    if _nexus_rs is None:
        raise ImportError(
            "The native Rust extension `nexus_rs` is not built yet. "
            "Run: cd nexus-py && maturin develop --release"
        )
    return _nexus_rs


def version() -> str:
    """Return the version of the loaded `nexus_rs` Rust backend."""
    return str(get_backend().version())


def has_engine() -> bool:
    """Return True if the `nexus_rs` build includes the optional GGUF `engine` feature."""
    return bool(get_backend().has_engine_feature())


def create_trainer(model_cfg: Any | None = None, train_cfg: Any | None = None) -> Any:
    """Create a Rust `Trainer` instance using the loaded `nexus_rs` backend."""
    rs = get_backend()
    mcfg = model_cfg if model_cfg is not None else rs.ModelConfig.tiny()
    tcfg = train_cfg if train_cfg is not None else rs.TrainConfig()
    return rs.Trainer(mcfg, tcfg)


def create_synthetic_dataset(length: int = 1024, vocab_size: int = 256) -> Any:
    """Create a Rust `ByteDataset` from synthetic tokens."""
    return get_backend().ByteDataset.from_synthetic(length, vocab_size)


def create_dataset_from_file(path: str, vocab_size: int = 256) -> Any:
    """Create a Rust `ByteDataset` from a file path."""
    return get_backend().ByteDataset.from_file(path, vocab_size)


def create_attention_lens(num_heads: int) -> Any:
    """Create a Rust `AttentionLens` instance."""
    return get_backend().AttentionLens(num_heads)


def create_nextgen_config(**kwargs: Any) -> Any:
    """Create a Rust `NextGenConfig` instance."""
    return get_backend().NextGenConfig(**kwargs)
