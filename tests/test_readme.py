"""The README's runnable Python examples run as pasted, and print what the README says they print.

A block is runnable when it imports what it uses and ranks with the free mock judge. Where a block shows its output
as a comment right after a ``print``, the comment is the line printed (the backtest example said 94-100% while the
package printed 96-100%, found while preparing 0.7.0)."""
from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parent.parent / "README.md"
BLOCKS = re.findall(r"```python\n(.*?)```", README.read_text(), re.S)
RUNNABLE = [b for b in BLOCKS if b.startswith(("from supposing", "import ")) and 'judge="mock"' in b]


def test_the_readme_has_runnable_examples():
    assert len(RUNNABLE) >= 2, "the quick start and the backtest example should be runnable as written"


@pytest.mark.parametrize("block", RUNNABLE, ids=lambda b: b.splitlines()[-1][:40])
def test_readme_example_runs_and_prints_what_it_says(block: str, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(block, str(README), "exec"), {"__name__": "__readme__"})
    lines = block.splitlines()
    promised = [lines[i + 1][2:] for i, line in enumerate(lines[:-1])
                if line.startswith("print(") and lines[i + 1].startswith("# ")]
    printed = out.getvalue().splitlines()
    for line in promised:
        assert line in printed, "README promises %r; the example printed %r" % (line, printed)
