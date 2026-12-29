"""Python UI/CLI bridge to the native Rust `nexus_rs` PyO3 extension.

Build the extension with:
    cd nexus-py && maturin develop --release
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
