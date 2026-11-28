from __future__ import annotations

import pytest

from supposing import posterior


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: spawns subprocesses")
    config.addinivalue_line("markers", "stats: many-trial statistical simulations; run with `make check-stats`")


@pytest.fixture
def smaller_sample(monkeypatch):
    """The quick sample (600 draws) behind every result, final ones too: coverage estimates stay honest, the
    tests stay quick."""
    monkeypatch.setattr(posterior, "FINAL", posterior.QUICK)
