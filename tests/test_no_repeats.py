"""sp-m1d.47: small sets do not pay for repeat judgements; sp-m1d.54: each item is shown first about half the time."""
from collections import Counter

import pytest

from supposing import RankConfig, planned_calls, rank


def _docs(n):
    return {"d%d" % i: "doc %d" % i for i in range(n)}


@pytest.mark.parametrize("both", [False, True])
@pytest.mark.parametrize("n", range(2, 10))
def test_no_ordered_pair_is_asked_twice_and_the_estimate_matches(n, both):
    for seed in (0, 7):
        r = rank(_docs(n), "x", judge="mock", both_orders=both, seed=seed)
        asked = Counter((c.item_a, c.item_b) for c in r.comparisons)
        assert max(asked.values()) == 1
        assert len(r.comparisons) == planned_calls(n, RankConfig(both_orders=both))


def test_two_items_cost_two_calls_one_in_each_order_and_the_note_says_why():
    r = rank(_docs(2), "x", judge="mock")
    assert {(c.item_a, c.item_b) for c in r.comparisons} == {("d0", "d1"), ("d1", "d0")}
    assert "judged in both orders" in (r.note or "")
    assert len({c.pair_id for c in r.comparisons}) == 1  # one pair: its meetings share a pair_id
    assert r.diagnostics["pairs_both_orders"] == 1


def test_planned_calls_small_sets():
    assert [planned_calls(n, RankConfig()) for n in (2, 3, 4, 5, 9)] == [2, 6, 12, 16, 32]
    assert planned_calls(4, RankConfig(both_orders=True)) == 12
    assert planned_calls(4, RankConfig(pairing="round_robin", rounds=3)) == 12
    assert planned_calls(2, RankConfig(repeats=True)) == 8


def test_repeats_asks_again_when_asked_for():
    r = rank(_docs(2), "x", judge="mock", repeats=True)
    assert len(r.comparisons) == 8
    asked = Counter((c.item_a, c.item_b) for c in r.comparisons)
    assert asked[("d0", "d1")] == asked[("d1", "d0")] == 4  # rematches alternate orders


def test_round_robin_stops_after_both_orders():
    r = rank(_docs(4), "x", judge="mock", pairing="round_robin", rounds=5)
    assert len(r.comparisons) == 12 and max(c.round for c in r.comparisons) == 2


@pytest.mark.parametrize("n", [5, 9, 20, 41, 100])
def test_each_item_is_shown_first_within_one_of_half(n):
    for seed in (0, 1, 7):
        r = rank(_docs(n), "x", judge="mock", seed=seed)
        lean = Counter()
        for c in r.comparisons:
            lean[c.item_a] += 1
            lean[c.item_b] -= 1
        # First minus second showings. Pairs are chosen by rating, so two items that both lean the same way can
        # meet and one must lean further: never past 3 (with 8 games: first in 3 to 5, rarely 2 or 6), mostly
        # within 2. A coin flip per pair put some items first in 0% or 100% of their comparisons.
        assert max(abs(v) for v in lean.values()) <= 3, (n, seed)
        assert sum(abs(v) <= 2 for v in lean.values()) >= 0.85 * n, (n, seed)


def test_order_is_reproducible():
    a = rank(_docs(12), "x", judge="mock", seed=3).comparisons
    b = rank(_docs(12), "x", judge="mock", seed=3).comparisons
    assert [(c.item_a, c.item_b) for c in a] == [(c.item_a, c.item_b) for c in b]
