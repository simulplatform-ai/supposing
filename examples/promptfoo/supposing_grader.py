"""A promptfoo grader that picks the best output in pairs, with Supposing.

promptfoo's ``select-best`` assertion hands every output of one test case to a grader and asks for the index
of the best. This grader compares the outputs two at a time against your criterion and answers with the
top-ranked one, so the verdict rests on many pairwise calls instead of one call that reads them all.

    assert:
      - type: select-best
        value: Which reply is most likely to keep the customer?
        provider:
          id: file://supposing_grader.py
          config:
            judge: mock      # free and offline; "quick" or an OpenRouter model id for a real judge

The full ranking, with each output's range of places, is printed to promptfoo's log and returned as the
grader's output after the index. Copy this file next to your promptfooconfig.yaml; it needs
``uv pip install supposing`` (or ``pip install supposing``) in the Python that promptfoo runs.
"""
from __future__ import annotations

import json
import sys
from typing import Any

from supposing import rank


def _text(output: Any) -> str:
    return output if isinstance(output, str) else json.dumps(output)


def call_api(prompt: str, options: dict, context: dict) -> dict:
    config = (options or {}).get("config") or {}
    test_vars = (context or {}).get("vars") or {}
    outputs, criteria = test_vars.get("outputs"), test_vars.get("criteria")
    if not outputs or not criteria:
        return {"error": "supposing_grader works only as the provider of a select-best assertion."}
    docs = {"output %d" % i: _text(o) for i, o in enumerate(outputs)}
    judge = config.get("judge", "quick")
    settings = {k: v for k, v in config.items() if k in ("rounds", "both_orders", "max_calls", "max_cost_usd", "seed")}
    try:
        ranking = rank(docs, criteria, judge=judge, **settings)
    except Exception as exc:  # a missing key or a bad judge name: show it in promptfoo, not a stack trace
        return {"error": "Supposing: %s" % exc}
    lines = ["%d. %s (could be %d-%d)" % (row["rank"], row["item_id"], row["rank_lo"], row["rank_hi"])
             for row in ranking.leaderboard]
    report = "%s (%d judge calls)\n%s" % (ranking.summary, len(ranking.comparisons), "\n".join(lines))
    print(report, file=sys.stderr)
    best = int(ranking.leaderboard[0]["item_id"].split()[-1])
    return {"output": "%d\n%s" % (best, report), "cost": ranking.cost_usd,
            "tokenUsage": {"numRequests": len(ranking.comparisons)}}
