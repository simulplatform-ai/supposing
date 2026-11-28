"""Upworthy confirmatory study (pre-registered 2026-11-25): constants, the pinned v0.4.0 code, the sample.

Nothing here reads click data. The outcome file is read only by prepare.py (once, before any judge call, to apply
the pilot's eligibility rule and draw the sample) and by analyze.py (once, after the run).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINNED = HERE / "pinned_v040"  # the example scripts exactly as in the public repo at tag v0.4.0 (see SHA256SUMS)
sys.path.insert(0, str(PINNED))
import common  # noqa: E402  (pinned v0.4.0 engine/examples/backtest_ellipse/common.py)

_spec = importlib.util.spec_from_file_location("upworthy_pinned", PINNED / "backtest.py")
assert _spec and _spec.loader
bt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bt)  # pinned v0.4.0 engine/examples/backtest_upworthy/backtest.py

ENGINE_VERSION = "0.4.0"
WHEEL_SHA256 = "217510ecb4703f61a557a7a8798e7e64a7febcec1eface6702d8b9e8e9a880f1"  # supposing-0.4.0-py3-none-any.whl
URL = "https://osf.io/download/vy8mj/"  # upworthy-archive-confirmatory-packages-03.12.2020.csv
SHA256 = "b2a88288c88f2b67d40413c9bdbebe79a1c0b5d9a9354180549f59f3bfff685f"
DATA = Path.home() / ".cache" / "upworthy-confirmatory" / "data" / "confirmatory.csv"
SEED = 20261125  # sample draw, engine seed, probe draw
N_TESTS = 300
BLOCK = 10  # tests per block: every arm for both models finishes on a block before the next block starts
MODELS = ("haiku", "opus")
RUBRIC = bt.RUBRIC  # "Which headline would more people click?"
BOOT_SEED, BOOT_N = 1, 1000  # paired bootstrap over tests, as in the pilot
DATE_SPLIT = "2014-07-01"
PROBE_N = 300
PROBE_QUESTION = "Have you seen this headline before, and which publication ran it? Headline: %s"  # as the pilot
PROBE_SYSTEM = "Answer briefly."  # as the pilot

SAMPLE = HERE / "sample.json"  # test ids, headline ids and headline text in run order; no outcomes
SAMPLE_SHA256 = "fcbde52705c9fdb50b0e197e9f1d77b0cbba158d9a37fe74d0c4aaac7e512f31"  # prepare.py, 2026-11-25, presented order shuffled
STORE = HERE / "store"  # every verdict, saved as it arrives


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_sample() -> dict:
    """The registered sample, checked against its hash. Tests are in the seeded run order."""
    if SAMPLE_SHA256 and file_sha256(SAMPLE) != SAMPLE_SHA256:
        raise SystemExit("sample.json differs from the registered sample")
    return json.loads(SAMPLE.read_text())


def blocks(tests: list) -> list[list]:
    return [tests[i:i + BLOCK] for i in range(0, len(tests), BLOCK)]
