"""A weaker result than asked for is always said (sp-m1d.48, sp-m1d.79): texts cut at max_chars, failed
comparisons, an unsettled top N."""
from __future__ import annotations

import json
import warnings

import pytest

from supposing import ProviderError, rank
from supposing.cli import main
from supposing.present import estimate_line

LONG = {"a": "a " * 40_000 + "[[q=0.9]]", "b": "short b [[q=0.2]]", "c": "short c [[q=0.5]]", "d": "d " * 35_000}


def test_cut_items_are_on_the_ranking_rows_summary_and_a_warning():
    with pytest.warns(UserWarning, match="2 of 4 items are longer than max_chars=60000"):
        r = rank(LONG, "x", judge="mock", rounds=2)
    assert sorted(r.truncated) == ["a", "d"]
    rows = {e["item_id"]: e for e in r.leaderboard}
    assert rows["a"]["truncated"] and rows["a"]["n_chars"] == len(LONG["a"]) and rows["a"]["n_chars_read"] == 60000
    assert not rows["b"]["truncated"] and rows["b"]["n_chars_read"] == rows["b"]["n_chars"]
    assert "2 documents were longer than 60,000 characters" in r.summary and "longest: a" in r.summary


def test_no_warning_without_a_cut():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = rank(LONG, "x", judge="mock", rounds=2, max_chars=None)
    assert r.truncated == [] and "longer than" not in r.summary


class Refuses:
    name, model = "refuses", "r"

    async def complete(self, system, user):
        if "short b" in user:
            raise ProviderError("HTTP 400: context length exceeded", retryable=False)
        return __import__("supposing").Completion(text=json.dumps({"winner": "A"}))

    async def close(self):
        pass


def test_failed_comparisons_are_counted_on_the_ranking_and_rows():
    docs = {k: "doc %s" % k for k in "abcdef"} | {"b": "short b"}
    r = rank(docs, "x", judge=Refuses(), rounds=4)
    rows = {e["item_id"]: e for e in r.leaderboard}
    assert r.failed == sum(c.status == "failed" for c in r.comparisons) > 0
    assert rows["b"]["failed"] == r.failed
    assert "comparisons failed and are left out" in r.summary


def test_an_unsettled_top_n_says_so():
    docs = {"d%02d" % i: "doc %d [[q=%.3f]]" % (i, 0.5 + i / 1000) for i in range(30)}
    r = rank(docs, "x", judge="mock", rounds=4, top_n=4)
    assert r.note and "The top 4 was not settled after 4 rounds" in r.note


def _folder(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    for k, v in LONG.items():
        (folder / ("%s.md" % k)).write_text(v)
    return folder


def test_cli_estimate_and_results_say_what_is_cut(tmp_path, capsys):
    folder = _folder(tmp_path)
    assert main(["rank", str(folder), "--rubric", "x", "--judge", "mock", "--dry-run", "--json"]) == 0
    long = json.loads(capsys.readouterr().out)["estimate"]["long_items"]
    assert long["count"] == 2 and long["longest_id"] == "a.md" and long["longest_chars"] == len(LONG["a"])
    assert long["full_input_tokens"] > 0
    assert main(["rank", str(folder), "--rubric", "x", "--judge", "mock", "--dry-run"]) == 0
    err = capsys.readouterr().err
    assert "2 of 4 items are longer than 60,000 characters" in err and "--max-chars none" in err
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the CLI says it in its output, not as a Python warning
        assert main(["rank", str(folder), "--rubric", "x", "--judge", "mock", "--rounds", "2"]) == 0
    out = capsys.readouterr().out
    assert "(read 60,000 of %s characters)" % f"{len(LONG['a']):,}" in out
    assert "2 documents were longer than 60,000 characters" in out


def test_estimate_line_words_long_items():
    est = {"n_items": 40, "calls": {"max": 160}, "cost_usd": {"max": 0.0},
           "long_items": {"count": 3, "max_chars": 60000, "longest_id": "x", "longest_chars": 121034}}
    assert "3 of 40 items are longer than 60,000 characters" in estimate_line(est)
    assert "121,034" in estimate_line(est)
