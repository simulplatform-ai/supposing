from __future__ import annotations

import hashlib
import math
import random
import re

import numpy as np
import pytest

from supposing import Completion, Item, backtest, planned_tune_calls, train_test_split, tune


class FeatureJudge:
    """A rubric-sensitive fake judge: each text carries ``[[f: evidence=0.8 polish=0.3]]``, and the judge
    scores a text by the features its rubric names. Records which texts it was shown, in order."""

    name = "features"
    model = "features"

    def __init__(self, sharpness: float = 6.0):
        self.sharpness = sharpness
        self.seen: list[tuple[str, str]] = []

    async def complete(self, system, user):
        criteria = re.search(r"<criteria>\n(.*?)\n</criteria>", user, re.S).group(1).lower()
        a, b = (re.search(r"<%s>\n(.*?)\n</%s>" % (t, t), user, re.S).group(1) for t in ("text_a", "text_b"))
        self.seen.append((a.split()[0], b.split()[0]))

        def score(text):
            feats = dict((k, float(v)) for k, v in re.findall(r"(\w+)=([0-9.]+)", text))
            return sum(v for k, v in feats.items() if k in criteria)

        p = 1 / (1 + math.exp(-self.sharpness * (score(a) - score(b))))
        u = int(hashlib.sha256(user.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        return Completion('{"reasoning": "r", "winner": "%s"}' % ("A" if u < p else "B"), cost_usd=0.001)

    async def close(self):
        pass


def corpus(n=80, seed=0, shuffle=False, noise=0.15):
    """The panel selected on evidence, with noise; polish is unrelated."""
    rng = np.random.default_rng(seed)
    evidence, polish = rng.random(n), rng.random(n)
    items = [Item(id="d%02d" % i, text="d%02d [[f: evidence=%.3f polish=%.3f]]" % (i, evidence[i], polish[i]))
             for i in range(n)]
    noisy = evidence + rng.normal(0, noise, n)
    cut = np.quantile(noisy, 0.7)
    outcomes = {it.id: int(noisy[i] >= cut) for i, it in enumerate(items)}
    if shuffle:
        values = list(outcomes.values())
        random.Random(seed).shuffle(values)
        outcomes = dict(zip(outcomes, values))
    return items, outcomes


BASE = "Prefer the more polished text."
EVIDENCE = "Prefer the text with stronger evidence."


def test_split_is_stratified_deterministic_and_keeps_groups():
    ids = ["d%02d" % i for i in range(20)]
    outcomes = {i: int(k < 5) for k, i in enumerate(ids)}
    groups = {"d00": "g", "d01": "g"}
    a = train_test_split(ids, outcomes, test_share=0.4, seed=3, groups=groups)
    assert a == train_test_split(list(reversed(ids)), outcomes, test_share=0.4, seed=3, groups=groups)
    assert set(a.train) | set(a.test) == set(ids) and not set(a.train) & set(a.test)
    assert ({"d00", "d01"} <= set(a.train)) or ({"d00", "d01"} <= set(a.test))
    selected_units = {groups.get(i, i) for i in a.test if outcomes[i]}
    assert len(selected_units) == 2  # 4 selected units (one is a group of two): 40% of them


def test_backtest_against_hand_computed_values():
    board = [{"item_id": i, "rank": r} for r, i in enumerate(["a", "b", "c", "d", "e"], start=1)]
    report = backtest(board, {"a": 1, "b": 0, "c": 1, "d": 0, "e": 0, "z": 1})
    # Selected a (rank 1) and c (rank 3) against rejected b, d, e: 5 of the 6 pairs are in the right order.
    assert report["n"] == 5 and report["auc"] == round(5 / 6, 3)
    assert report["top_k"] == 2 and report["top_k_share"] == 0.5 and report["chance_top_k"] == 0.4
    assert report["minority"] == 2 and report["auc_lo"] is None and report["top_k_hi"] is None
    assert report["line"].startswith("Against 5 past decisions, the ranking puts the better outcome above the worse "
                                     "83% of the time (chance is 50%). That is too few decisions for a reliable")
    assert "here 2 do" in report["line"]
    with pytest.raises(ValueError):
        backtest(board, {"a": 1, "b": 1})


def test_backtest_gives_no_interval_for_four_decisions_and_one_for_enough():
    board = [{"item_id": i, "rank": r} for r, i in enumerate("abcd", start=1)]
    few = backtest(board, {"a": 1, "b": 1, "c": 0, "d": 0})
    assert few["auc"] == 1.0 and few["auc_lo"] is None and "interval" in few["line"] and "100-100" not in few["line"]
    ids = ["d%02d" % i for i in range(20)]
    board = [{"item_id": i, "rank": r} for r, i in enumerate(ids, start=1)]
    enough = backtest(board, {i: int(k % 2 == 0) for k, i in enumerate(ids)})  # 10 and 10
    assert enough["minority"] == 10 and enough["auc_lo"] <= enough["auc"] <= enough["auc_hi"]
    assert "(90% interval " in enough["line"]


def _simulated_sample(rng, n, base, sig):
    """A latent quality z; the outcome is selected (1) with noise at about rate ``base``, or continuous when
    ``base`` is None; the ranking sees z with noise ``sig``."""
    z = rng.standard_normal(n)
    y = z + rng.standard_normal(n)
    if base is not None:
        y = (y > math.sqrt(2) * _norm_ppf(1 - base)).astype(float)
    return z + sig * rng.standard_normal(n), y


def _norm_ppf(p):
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < p else (lo, mid)
    return lo


def _true_auc(rng, base, sig, n=200000):
    s, y = _simulated_sample(rng, n, base, sig)
    a, b = rng.integers(0, n, (2, 400000))
    keep = y[a] > y[b]
    return float(np.mean(s[a][keep] > s[b][keep]))


@pytest.mark.stats
@pytest.mark.parametrize("base,sig", [(0.5, 0.5), (0.25, 0.5), (None, 0.5), (None, 2.0)])
def test_backtest_interval_covers_when_given(base, sig):
    """Where backtest() gives an interval (8 or more decisions off the most common outcome), it contains the
    true agreement about as often as it says. Measured 2026-11-29 (400 samples each, n from 10 to 60): 84-91%
    for selected/rejected outcomes, 89-93% for continuous ones. Without the rule, 4 to 10 binary decisions
    covered 35-80%."""
    rng = np.random.default_rng(7)
    truth = _true_auc(rng, base, sig)
    hits = given = 0
    for t in range(300):
        n = int(rng.integers(10, 61))
        s, y = _simulated_sample(rng, n, base, sig)
        if len(set(y.tolist())) < 2:
            continue
        order = np.argsort(-s)
        rank = np.empty(n)
        rank[order] = np.arange(1, n + 1)
        out = backtest([{"item_id": str(i), "rank": rank[i]} for i in range(n)], {str(i): y[i] for i in range(n)},
                       seed=t)
        if out["auc_lo"] is None:
            assert out["minority"] < 8
            continue
        given += 1
        hits += out["auc_lo"] <= truth <= out["auc_hi"]
    assert given >= 100
    assert 0.8 <= hits / given <= 0.97, "coverage %.2f over %d intervals" % (hits / given, given)


async def test_tuning_finds_the_rubric_the_panel_used_and_says_so_held_out():
    items, outcomes = corpus()
    tuning = await tune(items, outcomes, [BASE, EVIDENCE], FeatureJudge(), train_pairs=60, test_pairs=100)
    assert tuning.chosen == 1
    assert tuning.train[1]["gain_lo"] > 0
    assert tuning.test["chosen"]["agreement"] > 0.75 and tuning.test["base"]["agreement"] < 0.65
    assert tuning.test["gain_lo"] > 0
    assert tuning.line.startswith("Candidate 1 beat the base")
    assert len(tuning.calls) <= planned_tune_calls(2, 60, 100)
    assert tuning.cost_usd == pytest.approx(0.001 * len(tuning.calls))


async def test_no_test_item_is_judged_before_the_choice():
    items, outcomes = corpus()
    judge = FeatureJudge()
    tuning = await tune(items, outcomes, [BASE, EVIDENCE, "Prefer the shorter text."], judge, train_pairs=40)
    test_ids = set(tuning.split.test)
    n_train = sum(c.split == "train" for c in tuning.calls)
    assert n_train == 3 * 40
    assert not test_ids & {x for pair in judge.seen[:n_train] for x in pair}
    assert {x for pair in judge.seen[n_train:] for x in pair} <= test_ids


@pytest.mark.stats
async def test_shuffled_outcomes_give_no_reliable_improvement():
    """With outcomes unrelated to any feature, the acceptance rule should almost never pick a candidate."""
    chosen = 0
    for seed in range(30):
        items, outcomes = corpus(seed=seed, shuffle=True)
        tuning = await tune(items, outcomes, [BASE, EVIDENCE], FeatureJudge(), seed=seed, test_pairs=10)
        chosen += tuning.chosen != 0
    assert chosen <= 3, "a candidate was chosen in %d of 30 null runs" % chosen


@pytest.mark.stats
async def test_how_often_tune_chooses_a_candidate():
    """The rates quoted in the README, 100 runs each at 100 items and the default 60 train pairs (measured
    2026-11-29): no better candidate (outcomes shuffled) 1 of 100; a much better one (train gain about +37
    points) 85 of 100; a moderately better one (about +18 points) 25 of 100. At 40 items: 3, 76 and 23 of 100;
    at 400 items: 2, 95 and 15; with 200 train pairs at 100 items: 5, 100 and 46."""
    async def rate(noise, shuffle):
        chosen = 0
        for s in range(100):
            items, outcomes = corpus(n=100, seed=1000 + s, shuffle=shuffle, noise=noise)
            tuning = await tune(items, outcomes, [BASE, EVIDENCE], FeatureJudge(), seed=s, test_pairs=10)
            chosen += tuning.chosen != 0
        return chosen

    assert await rate(0.15, shuffle=True) <= 5
    assert await rate(0.15, shuffle=False) >= 80
    assert 5 <= await rate(0.6, shuffle=False) <= 35


class CountingJudge:
    name = "count"
    model = "count"

    def __init__(self):
        self.calls = 0

    async def complete(self, system, user):
        self.calls += 1
        return Completion('{"reasoning": "r", "winner": "A"}')

    async def close(self):
        pass


def test_continuous_outcomes_split_into_train_and_test_across_the_range():
    ids = ["d%02d" % i for i in range(30)]
    outcomes = {i: random.Random(k).random() for k, i in enumerate(ids)}
    sp = train_test_split(ids, outcomes, test_share=0.4)
    assert len(sp.test) == 12 and len(sp.train) == 18
    ordered = sorted(ids, key=outcomes.get)
    for third in (ordered[:10], ordered[10:20], ordered[20:]):  # every part of the range is in both sides
        assert set(third) & set(sp.test) and set(third) & set(sp.train)


@pytest.mark.parametrize("make", [lambda k: int(k < 12), lambda k: k % 5 + 1], ids=["binary", "1-5"])
def test_discrete_outcomes_keep_their_proportions(make):
    ids = ["d%02d" % i for i in range(30)]
    outcomes = {i: make(k) for k, i in enumerate(ids)}
    sp = train_test_split(ids, outcomes, test_share=0.4)
    assert len(sp.test) == 12
    for level in set(outcomes.values()):
        members = [i for i in ids if outcomes[i] == level]
        assert abs(sum(i in sp.test for i in members) - 0.4 * len(members)) <= 1


async def test_tune_with_continuous_outcomes_has_a_test_split():
    items = [Item(id="d%02d" % i, text="text %d" % i) for i in range(30)]
    outcomes = {it.id: random.Random(k).random() for k, it in enumerate(items)}
    judge = CountingJudge()
    t = await tune(items, outcomes, [BASE, EVIDENCE], judge, train_pairs=20, test_pairs=20)
    assert len(t.split.test) == 12 and t.test["pairs"] == 20
    assert "base" in t.test


async def test_a_split_with_no_test_pairs_is_refused_before_any_call():
    items = [Item(id="d%02d" % i, text="text %d" % i) for i in range(6)]
    outcomes = {it.id: float(k < 3) for k, it in enumerate(items)}
    judge = CountingJudge()
    with pytest.raises(ValueError, match="test_share") as err:
        await tune(items, outcomes, [BASE], judge, test_share=0.05, train_pairs=5, test_pairs=5)
    assert judge.calls == 0
    assert "outcomes" not in str(err.value).split(":")[0]  # says what is wrong: the split, not the outcomes


def test_backtest_with_continuous_outcomes():
    ids = ["d%02d" % i for i in range(20)]
    outcomes = {i: k / 7.0 for k, i in enumerate(ids)}
    board = [{"item_id": i, "rank": 20 - k} for k, i in enumerate(ids)]  # perfectly ordered
    out = backtest(board, outcomes)
    assert out["auc"] == 1.0 and out["n"] == 20
    assert out["top_k"] >= 2  # not just the single best value
    assert "Of the 1 best" not in out["line"]
