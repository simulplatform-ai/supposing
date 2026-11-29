"""The Inspect scorer is an optional extra: the core never needs inspect_ai."""
from __future__ import annotations

import importlib.util
import subprocess
import sys

import pytest


def test_core_imports_without_inspect_ai():
    code = "import sys, supposing; assert 'inspect_ai' not in sys.modules; print(supposing.__version__)"
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)


@pytest.mark.skipif(importlib.util.find_spec("inspect_ai") is not None, reason="inspect_ai is installed")
def test_scorer_module_says_how_to_install_the_extra():
    with pytest.raises(ImportError, match=r"supposing\[inspect\]"):
        import supposing.inspect  # noqa: F401
