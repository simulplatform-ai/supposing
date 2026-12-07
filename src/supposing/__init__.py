"""Supposing: rank documents with LLM judges.

    from supposing import rank
    ranking = rank({"a.md": text_a, "b.md": text_b, ...}, "Which proposal is most fundable?", judge="mock")
    ranking.leaderboard

Three layers, each usable on its own:

- ``rank`` and ``run_ranking`` run a whole ranking in this process and return a ``Ranking``.
- ``next_action``, ``plan_round`` and ``results`` are the run as a pure state machine over ``Comparison``
  rows, for running it from a job queue or across workers. ``judge_pair``, ``apply_verdict`` and
  ``apply_error`` make and record one judge call.
- ``backtest`` and ``tune`` check a judge against past decisions, and pick the rubric that predicts them
  best, measured on held-out decisions.
- ``supposing.samples`` holds sample datasets for a first ranking with no files of your own.
- ``supposing.present`` words runs, results, estimates and errors for agents and terminals.
- ``Provider`` (built with ``make_provider``) is the judge; ``RunStore`` (``MemoryStore``, ``SQLiteStore``)
  is where a run's comparisons are kept.
"""
from __future__ import annotations

from . import present, samples
from .backtest import Split, TuneCall, Tuning, backtest, decided_pairs, planned_tune_calls, train_test_split, tune
from .errors import SupposingError
from .guard import addresses_judge
from .judge import (
    NUDGE,
    SYSTEM_PROMPT,
    Example,
    JudgePrompt,
    Verdict,
    apply_error,
    apply_verdict,
    judge_pair,
    load_examples,
    read_prompt,
    run_fingerprint,
)
from .providers import Completion, Provider, ProviderError, make_provider
from .ranking import (
    MAX_ATTEMPTS,
    Action,
    Comparison,
    ConfigError,
    Item,
    RankConfig,
    affordable,
    fewest_calls,
    next_action,
    plan_round,
    planned_calls,
    results,
    timeline,
)
from .report import display_groups, judge_checks, summarize, tiers
from .rubric import Rubric
from .runner import JudgeFunction, Ranking, RunError, arank, make_judge, rank, run_ranking
from .store import MemoryStore, RunStore, SQLiteStore
from .text import clean_text, decode_text, html_to_text

__version__ = "0.8.0"


__all__ = [
    # Run a ranking
    "rank", "arank", "run_ranking", "make_judge", "Ranking", "SupposingError", "RunError", "Item", "Rubric", "RankConfig", "ConfigError", "planned_calls",
    "fewest_calls",
    # The state machine
    "Comparison", "Action", "next_action", "affordable", "plan_round", "results", "timeline", "MAX_ATTEMPTS",
    # Results in words
    "summarize", "tiers", "display_groups", "judge_checks", "present", "samples",
    # Check and tune a judge against past decisions
    "backtest", "train_test_split", "Split", "tune", "Tuning", "TuneCall", "decided_pairs", "planned_tune_calls",
    # One judge call
    "judge_pair", "apply_verdict", "apply_error", "SYSTEM_PROMPT", "NUDGE", "run_fingerprint",
    "Verdict", "read_prompt", "addresses_judge",
    # Customising the judge
    "Example", "load_examples", "JudgePrompt", "JudgeFunction",
    # Judges and stores
    "Provider", "Completion", "ProviderError", "make_provider", "RunStore", "MemoryStore", "SQLiteStore",
    # Reading files into text, as every surface does
    "clean_text", "decode_text", "html_to_text",
]
