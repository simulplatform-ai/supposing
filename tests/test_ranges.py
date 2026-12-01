"""The ranges: read off a sample of the rankings that could have produced the verdicts (``supposing.posterior``).

Planted-truth checks with fixed seeds, quick enough for ``make check``. The many-trial grid behind the table on
docs/concepts/intervals.md is ``research/calibration/grid.py``.
"""
from __future__ import annotations

import numpy as np
import pytest
from test_statistics import judge_run, true_ratings

from supposing import RankConfig, posterior, rating, results, summarize
from supposing.cli import output


def rows_of(n: int, rounds: int, seed: int, theta=None, **cfg) -> tuple[list, list, np.ndarray]:
    theta = np.random.default_rng(seed).normal(0, 1, n) if theta is None else np.asarray(theta, dtype=float)
    items, comps = judge_run(theta, RankConfig(rounds=rounds, seed=seed, **cfg), seed=seed)
    return items, comps, true_ratings(theta)


def verdict(a: str, b: str, winner: str | None, k: int, round_no: int = 1) -> dict:
    return {"id": "c%d" % k, "round": round_no, "pair_id": k, "item_a": a, "item_b": b, "winner_item": winner,
            "tie": winner is None}


def test_scores_and_places_are_the_fits_whatever_the_sample():
    """The sample only makes the ranges: a different seed moves them a little and leaves every score and place."""
    items, comps, _ = rows_of(12, 8, seed=1)
    one, two = results(items, comps, seed=0)["leaderboard"], results(items, comps, seed=7)["leaderboard"]
    log = rating.MatchLog([it.id for it in items], [c.as_rating_row() for c in comps])
    fitted = dict(zip(log.item_ids, np.round(rating.to_elo(log.fit()), 1)))
    assert [(e["item_id"], e["rating"], e["rank"]) for e in one] == [(e["item_id"], e["rating"], e["rank"]) for e in two]
    assert all(e["rating"] == fitted[e["item_id"]] for e in one)
    assert [e["rating_lo"] for e in one] != [e["rating_lo"] for e in two]
    assert one == results(items, comps, seed=0)["leaderboard"]  # the same seed gives the same ranges


def test_every_row_holds_its_own_score_and_place_and_the_chances_add_up():
    items, comps, _ = rows_of(20, 6, seed=2)
    board = results(items, comps, top_n=5)["leaderboard"]
    for e in board:
        assert e["rating_lo"] <= e["rating"] <= e["rating_hi"] and e["rank_lo"] <= e["rank"] <= e["rank_hi"]
        assert 0 <= e["p_first"] <= 1 and 0 <= e["p_top_n"] <= 1
    assert sum(e["p_first"] for e in board) == pytest.approx(1, abs=0.02)
    assert sum(e["p_top_n"] for e in board) == pytest.approx(5, abs=0.05)
    within = [e["p_best_within"] for e in board]
    assert within == sorted(within) and within[-1] == 1
    assert board[-1]["p_split_below"] is None and all(0 <= e["p_split_below"] <= 1 for e in board[:-1])


def test_ranges_hold_the_planted_scores_about_nine_times_in_ten():
    """A typical collection at the defaults (12 items, 8 rounds), 60 runs. The targets are in the docs table."""
    hits = rank_hits = total = 0
    for seed in range(60):
        items, comps, truth = rows_of(12, 8, seed)
        true_rank = rating.ranks_of(truth)
        board = {e["item_id"]: e for e in results(items, comps, seed=seed)["leaderboard"]}
        for i, it in enumerate(items):
            e = board[it.id]
            hits += e["rating_lo"] <= truth[i] <= e["rating_hi"]
            rank_hits += e["rank_lo"] <= true_rank[i] <= e["rank_hi"]
            total += 1
    assert 0.86 <= hits / total <= 0.94, "score ranges held %.3f" % (hits / total)
    assert 0.90 <= rank_hits / total <= 0.98, "rank ranges held %.3f" % (rank_hits / total)


def test_equal_items_are_never_told_apart():
    """Ten items the judge cannot tell apart, 40 runs: no run names a winner outright or draws a line between
    groups, and most runs say that the judge cannot separate them."""
    cannot = 0
    for seed in range(40):
        items, comps, _ = rows_of(10, 8, seed, theta=np.zeros(10))
        res = results(items, comps, seed=seed)
        sentence = summarize(res["leaderboard"], res["diagnostics"], caution=False)
        cannot += sentence.startswith("The judge can't reliably separate most of these items.")
        assert "ranks first." not in sentence and "stand apart" not in sentence, sentence
        assert res["leaderboard"][0]["p_first"] < 0.95 and len(res["groups"]) == 1
    assert cannot >= 32  # 35 here; the other runs say "the best could be any of the first 8" or more


def test_a_decisive_judge_gets_a_winner_and_groups():
    items, comps, _ = rows_of(6, 3, seed=3, theta=[0, 0.2, 0.4, 6, 6.2, 12], pairing="round_robin",
                             repeats=True)
    res = results(items, comps)
    sentence = summarize(res["leaderboard"], res["diagnostics"], caution=False)
    assert sentence.startswith("item 5 ranks first.") or sentence.startswith("i05 ranks first."), sentence
    assert "groups stand apart" in sentence and len(res["groups"]) >= 2
    assert res["leaderboard"][0]["p_first"] >= 0.95 and res["diagnostics"]["pairs_ordered"] > 0.5


def test_an_unbeaten_item_is_marked_and_the_table_says_what_the_mark_means(capsys):
    items = [{"id": x, "title": x} for x in "abcd"]
    pairs = [("a", "b", "a"), ("a", "c", "a"), ("a", "d", "a"), ("b", "c", "b"), ("c", "b", "c"), ("b", "d", "b"),
             ("c", "d", "c"), ("d", "c", "d"), ("d", "b", "b")]
    comps = [verdict(a, b, w, k) for k, (a, b, w) in enumerate(pairs)]
    out = rating.compute_results(items, comps)
    board = {e["item_id"]: e for e in out["leaderboard"]}
    assert board["a"]["open_end"] == "high" and board["b"]["open_end"] is None
    assert board["a"]["rating_hi"] - board["a"]["rating"] > board["a"]["rating"] - board["a"]["rating_lo"]
    output.print_results({"type": "ranking", "summary": "s", "ranking": out})
    text = capsys.readouterr().out
    assert "interval" not in text and "%.0f" % board["a"]["rating_hi"] not in text  # places by default (sp-m1d.56)
    output.print_results({"type": "ranking", "summary": "s", "ranking": out}, scores=True)
    text = capsys.readouterr().out
    # An open end is worded, not printed as a number no verdict limits.
    assert "%.0f or more" % board["a"]["rating_lo"] in text and "%.0f" % board["a"]["rating_hi"] not in text
    assert "won (or lost) every comparison" in text
    lost_all = rating.compute_results(items, [verdict(x, "d", x, k) for k, x in enumerate("abcabc")])
    low = {e["item_id"]: e for e in lost_all["leaderboard"]}["d"]
    assert low["open_end"] == "low"
    assert output.score_range(low) == "%.0f or less" % low["rating_hi"]
    assert output.score_range({"rating_lo": -372.4, "rating_hi": 1150.2, "open_end": None}) == "0 to 1150"


def test_the_sample_table_has_no_negative_or_open_numbers(capsys):
    """sp-m1d.56: the first table a user sees."""
    import re

    from supposing.cli import main
    assert main(["rank", "--sample", "stories", "--judge", "mock", "--scores"]) == 0
    table = capsys.readouterr().out
    assert not re.search(r"(?<![\w-])-\d", table.split("rank  could be")[1].split("\n\n")[0])
    assert "*" not in table


def test_two_items_get_a_sentence(capsys, tmp_path):
    from supposing.cli import main
    (tmp_path / "a.md").write_text("one [[q=0.9]]")
    (tmp_path / "b.md").write_text("two [[q=0.1]]")
    assert main(["rank", str(tmp_path), "--rubric", "x", "--judge", "mock"]) == 0
    out = capsys.readouterr().out
    assert "a.md beat b.md in both orders." in out and "rank  could be" not in out


def test_an_item_with_no_verdicts_could_be_anywhere():
    items = [{"id": x} for x in "abcdef"]
    comps = [verdict(a, b, a, k) for k, (a, b) in enumerate([("a", "b"), ("b", "c"), ("c", "d"), ("a", "c"),
                                                              ("b", "d"), ("a", "d"), ("d", "e"), ("c", "e")])]
    board = {e["item_id"]: e for e in rating.compute_results(items, comps)["leaderboard"]}
    assert board["f"]["few_verdicts"] and (board["f"]["rank_lo"], board["f"]["rank_hi"]) == (1, 6)
    assert board["f"]["open_end"] is None


def test_no_verdicts_no_sample():
    out = rating.compute_results([{"id": "a"}, {"id": "b"}], [])
    assert out["n_draws"] == 0 and out["diagnostics"]["pairs_ordered"] is None
    assert [(e["rank_lo"], e["rank_hi"], e["p_first"]) for e in out["leaderboard"]] == [(1, 2, None), (1, 2, None)]


def test_a_repeat_that_agrees_is_not_counted_as_fresh_in_a_sparse_run():
    """Twenty items, four rounds, then every question asked three more times with the same answer. A judge that
    repeats itself adds little, so the ranges must not narrow the way twelve more rounds of fresh verdicts narrow
    them. (They widen a little: the scores shown count every verdict and move out, and each range holds its
    score.)"""
    items, comps, _ = rows_of(20, 16, seed=5)
    metas = [it.meta() for it in items]
    fresh = [c.as_rating_row() for c in comps]
    rows = [r for r in fresh if r["round"] <= 4]
    again = [dict(r, id="%s-x%d" % (r["id"], k), round=4 + k) for k in (1, 2, 3) for r in rows]
    assert len(rows + again) == len(fresh)

    def width(log_rows: list) -> float:
        board = rating.compute_results(metas, log_rows)["leaderboard"]
        return float(np.mean([e["rating_hi"] - e["rating_lo"] for e in board]))

    once = width(rows)
    assert width(rows + again) > 0.9 * once and width(fresh) < 0.75 * once
    sampled = rating.sample_scores(rating.MatchLog([m["id"] for m in metas], rows + again))
    assert sampled is not None and sampled["copy_same"] > 0.7  # the run itself shows that its repeats are copies


def test_when_every_ordered_pair_was_asked_a_repeat_counts_in_full(monkeypatch):
    """A copy counts for the share of ordered pairs asked. In a round robin in both orders that share is 1: the
    judge's settled view of every pair is the thing being estimated."""
    seen = {}
    sample = posterior.sample

    def spy(*args, **kw):
        seen.update(kw)
        return sample(*args, **kw)

    monkeypatch.setattr(posterior, "sample", spy)
    items, comps, _ = rows_of(5, 2, seed=6, pairing="round_robin", both_orders=True)
    results(items, comps)
    assert seen["copy_weight"] == 1.0 and int((seen["kinds"] > 0).sum()) > 0
    items, comps, _ = rows_of(30, 4, seed=6)
    results(items, comps)
    assert seen["kinds"] is None  # no pair asked twice: nothing to learn about repeats


def test_a_tie_is_the_same_two_half_rows_in_the_fit_and_in_the_sample(monkeypatch):
    seen = {}
    sample = posterior.sample

    def spy(n, win_idx, lose_idx, **kw):
        seen.update(kw, win_idx=win_idx, lose_idx=lose_idx)
        return sample(n, win_idx, lose_idx, **kw)

    monkeypatch.setattr(posterior, "sample", spy)
    items = [{"id": x} for x in "abc"]
    comps = [verdict("a", "b", "a", 0), verdict("b", "c", None, 1), verdict("a", "c", "a", 2)]
    log = rating.MatchLog(["a", "b", "c"], comps)
    out = rating.compute_results(items, comps)
    assert seen["win_idx"] is not None and list(seen["win_idx"]) == list(log.win_idx)
    assert list(seen["weights"]) == list(log.base) == [1.0, 1.0, 0.5, 0.5]
    board = {e["item_id"]: e for e in out["leaderboard"]}
    assert board["b"]["ties"] == board["c"]["ties"] == 1 and board["b"]["rating"] == board["c"]["rating"]
    assert (board["b"]["rank_lo"], board["b"]["rank_hi"]) == (board["c"]["rank_lo"], board["c"]["rank_hi"])


def test_the_quick_sample_agrees_with_the_full_one():
    items, comps, _ = rows_of(30, 8, seed=9)
    full = {e["item_id"]: e for e in results(items, comps, top_n=5)["leaderboard"]}
    quick = {e["item_id"]: e for e in results(items, comps, top_n=5, quick=True)["leaderboard"]}
    gaps = [abs(full[i]["p_top_n"] - quick[i]["p_top_n"]) for i in full]
    ends = [abs(full[i]["rating_lo"] - quick[i]["rating_lo"]) for i in full]
    assert max(gaps) < 0.08 and float(np.mean(ends)) < 25


def test_the_sampler_recovers_scores_drawn_from_its_own_model():
    """When the model is right the ranges must be right: 40 items with planted scores, many verdicts each."""
    rng = np.random.default_rng(0)
    theta = rng.normal(0, 1.2, 40)
    a = rng.integers(0, 40, 4000)
    b = (a + rng.integers(1, 40, 4000)) % 40
    a_won = rng.random(4000) < 1 / (1 + np.exp(theta[b] - theta[a]))
    out = posterior.sample(40, np.where(a_won, a, b), np.where(a_won, b, a), seed=1, **posterior.QUICK)
    draws = out["theta"]
    centred = theta - theta.mean()
    inside = (np.quantile(draws, 0.05, axis=0) <= centred) & (centred <= np.quantile(draws, 0.95, axis=0))
    assert inside.mean() >= 0.8 and abs(draws.mean(axis=0) - centred).max() < 0.5
    assert 0.9 < float(np.std(draws.mean(axis=0)) / np.std(centred)) < 1.1
