from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).parents[1]

_RESULT_COLUMN = re.compile(r"result|measured|observed|actual", re.I)
_UNMEASURED = ("BENCHMARKED", "ESTIMATED", "NOT MEASURED")


def _marked_result_cells() -> list[tuple[str, str]]:
    r"""
    Every cell in every result column of every bundled markdown table.

    A header row is recognized structurally -- the line immediately above a
    separator line -- not by looking like a header. A conclusion like "Promote only
    per-task calibrated results" contains the word "results", and guessing from
    content would turn that line into a header and misread the columns for
    everything after it.

    """

    found: list[tuple[str, str]] = []
    for path in sorted((ROOT / "docs").glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        column = -1
        for index, line in enumerate(lines):
            row = line.strip()
            if not row.startswith("|"):
                column = -1
                continue
            cells = [cell.strip() for cell in row.strip("|").split("|")]
            following = lines[index + 1].strip() if index + 1 < len(lines) else ""
            is_header = following.startswith("|") and set(
                following.strip("|").replace("|", "").replace(" ", "")
            ) <= set("-:")
            if set(cells[0]) <= set("-: "):
                continue
            if is_header:
                column = next(
                    (
                        position
                        for position, cell in enumerate(cells)
                        if _RESULT_COLUMN.search(cell)
                    ),
                    -1,
                )
                continue
            if 0 < column < len(cells):
                found.append((path.name, cells[column]))
    return found


def test_every_measured_result_in_the_docs_is_marked_unmeasured() -> None:
    r"""
    No table may silently carry a number that a run has not produced.

    The standing claim of the repository is that nothing here is measured until a
    run with a name records it. That claim is only worth something if a filled-in
    result cell is actually checked, so this test reviews the result columns of
    the bundled tables. A grep for the exact string ``BENCHMARKED`` is satisfied
    by any paragraph that happens to use that phrase, and it says nothing about
    the rows.

    """
    cells = _marked_result_cells()
    for name, value in cells:
        assert any(mark in value.upper() for mark in _UNMEASURED), (
            f"{name}: result cell reports {value!r} without a BENCHMARKED or "
            "ESTIMATED mark; nothing here has been measured on named hardware"
        )
    assert cells, "no result table found, so the walk verified nothing"


def test_the_experiment_matrix_is_still_present() -> None:
    r"""The gate that the load experiments must pass through must not be deleted."""

    spec = (ROOT / "docs" / "architecture_specification.md").read_text(encoding="utf-8")
    assert "Architecture experiment matrix" in spec
    assert "Speculative decoding" in spec


def test_the_readme_does_not_claim_a_quality_result() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "BENCHMARKED" in readme
    assert not re.search(r"\bwe (achieve|reach|obtain|outperform)", readme, re.I)


def _import_statement_lines(text: str) -> list[str]:
    r"""
    Every import statement in ``text``, with parenthesized ones joined onto one line.

    A formatter wraps a long ``from x import a, b, ...`` across multiple lines, and
    the per-line check below would then read the member list as a lone ``(``.
    Balancing the import statement's continuation correctly keeps the check talking
    about the names rather than about how they were wrapped.

    """

    lines = text.splitlines()
    opener = re.compile(r"^from [\w.]+ import .*\($")
    statements: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if opener.match(line):
            while index < len(lines) and ")" not in lines[index]:
                line += " " + lines[index].strip()
                index += 1
            if index < len(lines):
                line += " " + lines[index].strip()
                index += 1
        statements.append(line)
    return statements


def test_readme_snippets_import() -> None:
    r"""
    Every ``from model import ...`` in the bundled docs must resolve.

        README and the spec both present the public import surface, and both were wrong
        at the same time: the vision tower exists in ``model/video.py`` but was not
    exported, so all of those code snippets raised ImportError when copied.

    """
    import importlib

    package = importlib.import_module("model")
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        for line in _import_statement_lines(path.read_text("utf-8")):
            for module, names in re.findall(r"from ([\w.]+) import ([^\n`]+)", line):
                imported = importlib.import_module(module)
                for item in names.split(","):
                    item = item.strip().strip("`()").strip()
                    if not item:
                        continue
                    name = item.split(" as ", 1)[0].strip()
                    assert hasattr(imported, name), (
                        f"{path.name}: `from {module} import {name}` fails"
                    )
    assert package.nexusForCausalLM.__name__ == "nexusForCausalLM"
