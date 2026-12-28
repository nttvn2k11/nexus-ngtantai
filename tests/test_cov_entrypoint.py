r"""
Entry point for ``python3 -m llm``.

Three commands that no other test touches, because nothing imports this module: it exists only
to be run as a script. That is exactly why it is still broken without anyone complaining -- an
entry point renamed in ``llm.cli`` so that all the other tests stay green while
``python -m llm`` alone breaks.
"""

from __future__ import annotations

import runpy
import subprocess
import sys

import pytest


def test_the_entry_point_exposes_the_cli_main() -> None:
    r"""``-m llm`` must hit the very ``main`` the tests call directly."""

    import llm.__main__ as entry
    from llm.cli import main

    assert entry.main is main


def test_running_the_module_exits_with_the_cli_status(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""
    The ``__main__`` block must pass the CLI's return code through as the exit code.

    By convention ``main`` returns an int; swallowing it would make every failed
    command exit with code 0, which callers cannot distinguish from success.
    """

    monkeypatch.setattr("llm.cli.main", lambda: 7)

    with pytest.raises(SystemExit) as raised:
        runpy.run_module("llm", run_name="__main__")

    assert raised.value.code == 7


def test_python_m_llm_runs() -> None:
    r"""
    The documented command actually starts.

    An import error, a wrong ``-m`` target, or a missing console dependency
    shows up only here.
    """

    completed = subprocess.run(
        [sys.executable, "-m", "llm", "--help"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "usage" in completed.stdout.lower()
