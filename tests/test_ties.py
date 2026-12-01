"""A judge that deliberately names no winner (sp-reg.43): nudged once, then recorded as a tie."""
import asyncio
import json

import pytest

from supposing import Completion, Item, RankConfig, SQLiteStore, rank, results, run_ranking
from supposing.judge import NUDGE, judge_pair, parse_reply, verdict_from
from supposing.ranking import Comparison
from supposing.report import judge_checks, summarize
from supposing.runner import RunError

NEMO = '{"winner": "None", "reasoning": "Both texts are nearly identical; neither document satisfies the criteria."}'


class Scripted:
    """A provider that replies from a script: a function of (call number, user message) to the reply text."""

    name = "scripted"
    model = "scripted"

    def __init__(self, reply):
        self.reply = reply
        self.users: list[str] = []

    async def complete(self, system, user):
        self.users.append(user)
        return Completion(self.reply(len(self.users), user), prompt_tokens=100, completion_tokens=20, cost_usd=0.001)

    async def close(self):
        pass


@pytest.mark.parametrize("raw", [
    NEMO, '{"winner": null, "reasoning": "x"}', '{"winner": "neither"}', '{"winner": "Tie"}', '{"winner": "both"}',
    '{"winner": "equal"}', '{"winner": "draw."}', '{"winner": "No winner"}', '{"winner": "N/A"}',
    'thinking... {"reasoning": "close", "winner": "NONE"}',
])
def test_a_deliberate_no_winner_is_read_as_a_tie(raw):
    assert parse_reply(raw)[0] == "tie"


@pytest.mark.parametrize("raw", [
    "Neither text satisfies the criteria.", "I think it's a tie.", '{"reasoning": "neither"}', '{"winner": ""}',
    '{"winner": "A or B"}', "",
])
def test_free_text_is_not_guessed_at(raw):
    assert parse_reply(raw)[0] is None


def test_a_and_b_still_read_as_before():
    assert parse_reply('{"reasoning": "r", "winner": "Text B"}')[0] == "B"
    assert parse_reply('winner: A')[0] == "A"


def test_a_decline_is_nudged_once_then_recorded_as_a_tie():
    judge = Scripted(lambda n, user: NEMO)
    v = asyncio.run(judge_pair(judge, "Q?", "one", "two"))
    assert v.winner == "tie" and v.nudged and v.attempts == 2
    assert NUDGE not in judge.users[0] and judge.users[1].endswith(NUDGE)
    assert "A" in NUDGE and "B" in NUDGE
    assert v.completion.cost_usd == pytest.approx(0.002) and v.completion.prompt_tokens == 200


def test_the_nudge_can_settle_it():
    judge = Scripted(lambda n, user: NEMO if n == 1 else '{"reasoning": "A is a little clearer", "winner": "A"}')
    v = asyncio.run(judge_pair(judge, "Q?", "one", "two"))
    assert v.winner == "A" and v.nudged and v.attempts == 2


def test_never_more_than_two_paid_calls():
    judge = Scripted(lambda n, user: "garbled" if n == 1 else NEMO)  # unreadable, then a decline: no third call
    v = asyncio.run(judge_pair(judge, "Q?", "one", "two"))
    assert v.attempts == 2 and len(judge.users) == 2 and v.winner == "tie" and not v.nudged
    judge = Scripted(lambda n, user: NEMO if n == 1 else "garbled")  # a decline, then unreadable after the nudge
    v = asyncio.run(judge_pair(judge, "Q?", "one", "two"))
    assert v.attempts == 2 and v.winner is None


def test_judge_functions_can_answer_tie():
    assert verdict_from("tie").winner == "tie"
    assert verdict_from({"winner": None, "reasoning": "same"}).winner == "tie"
    assert verdict_from({"winner": "neither"}).winner == "tie"
    assert verdict_from("maybe").winner is None
    assert verdict_from(None).winner is None


DOCS = {"a": "The meeting is at noon.", "b": "The meeting is at 12pm.", "c": "Meeting: noon.", "d": "At noon, meet."}


def nemo_like(n, user):
    """mistral-nemo on near-identical items: declines half the time, and once more after the nudge. Keyed on the
    pair's texts, not the whole prompt: the prompt carries a random code each call, and hash() is salted."""
    import zlib

    from supposing import read_prompt

    blocks = read_prompt(user)
    key = zlib.crc32((blocks.get("text_a", "") + "|" + blocks.get("text_b", "")).encode())
    if NUDGE in user:
        return NEMO if key % 3 else '{"reasoning": "r", "winner": "B"}'
    return NEMO if key % 2 else '{"reasoning": "r", "winner": "A"}'


def test_the_nemo_rehearsal_completes_with_ties_not_failures(tmp_path):
    """Before sp-reg.43 every "None" was unreadable: retried, then failed, and charged on the hosted service."""
    judge = Scripted(lambda n, user: NEMO)
    r = rank(DOCS, "Which is clearer?", judge=judge, rounds=3, store=SQLiteStore(tmp_path / "run.db"))
    assert all(c.status == "done" and c.tie and c.winner_item is None for c in r.comparisons)
    assert len(judge.users) == 2 * len(r.comparisons)  # one nudge each, nothing else
    d = r.diagnostics
    assert d["ties"] == len(r.comparisons) and d["tie_rate"] == 1.0 and d["nudged"] == len(r.comparisons)
    assert {e["ties"] for e in r.leaderboard} == {3}
    assert all(e["rank_lo"] == 1 and e["rank_hi"] == 4 for e in r.leaderboard)
    assert "every comparison a tie" in r.summary
    checks = {c["key"]: c for c in d["reliability"]["checks"]}
    assert d["reliability"]["checks"][0]["key"] == "ties" and checks["ties"]["grade"] == "poor"
    # saved state keeps the ties, and a resumed run reuses them
    again = rank(DOCS, "Which is clearer?", judge=judge, rounds=3, store=SQLiteStore(tmp_path / "run.db"))
    assert len(judge.users) == 2 * len(r.comparisons) and again.diagnostics["ties"] == d["ties"]


def test_mixed_ties_and_verdicts():
    judge = Scripted(nemo_like)
    r = rank(DOCS, "Which is clearer?", judge=judge, rounds=4, both_orders=True)
    d = r.diagnostics
    ties = sum(c.tie for c in r.comparisons)
    assert 0 < ties < len(r.comparisons) and d["ties"] == ties
    assert d["decided"] == len(r.comparisons) - ties
    assert d["nudged"] == sum(c.nudged for c in r.comparisons)
    assert sum(e["wins"] for e in r.leaderboard) == d["decided"]
    assert sum(e["ties"] for e in r.leaderboard) == 2 * ties


def _comp(i, a, b, winner=None, tie=False, pair=None):
    return Comparison(id="c%d" % i, round=1 + i // 2, pair_id=pair or i, item_a=a, item_b=b, status="done",
                      winner_item=winner, tie=tie)


ITEMS = [Item("x", "one"), Item("y", "two")]


def test_two_items_that_always_tie_are_not_separated():
    res = results(ITEMS, [_comp(i, "x", "y", tie=True) for i in range(10)])
    rows = {e["item_id"]: e for e in res["leaderboard"]}
    assert rows["x"]["rating"] == rows["y"]["rating"] == 1500
    assert all((e["rank_lo"], e["rank_hi"]) == (1, 2) for e in res["leaderboard"])
    assert len(res["groups"]) == 1
    assert "clearly" not in summarize(res["leaderboard"], res["diagnostics"])


def test_a_split_record_in_both_orders_is_not_separated():
    comps = []
    for p in range(6):  # each pair judged both ways, and the first-shown wins: 6-6
        comps += [_comp(2 * p, "x", "y", winner="x", pair=p + 1), _comp(2 * p + 1, "y", "x", winner="y", pair=p + 1)]
    res = results(ITEMS, comps)
    assert all((e["rank_lo"], e["rank_hi"]) == (1, 2) for e in res["leaderboard"])
    assert len(res["groups"]) == 1
    assert "clearly" not in summarize(res["leaderboard"], res["diagnostics"])


def test_a_tie_counts_half_a_win_each():
    one_win = results(ITEMS, [_comp(0, "x", "y", winner="x")] + [_comp(i, "x", "y", tie=True) for i in range(1, 10)])
    dropped = results(ITEMS, [_comp(0, "x", "y", winner="x")])
    gap = lambda res: abs(res["leaderboard"][0]["rating"] - res["leaderboard"][1]["rating"])  # noqa: E731
    assert 0 < gap(one_win) < gap(dropped)


def test_p_top_n_shares_a_tie_block_at_the_cut():
    items = [Item(k, k) for k in "wxyz"]
    comps = [_comp(i, "x", "y", tie=True) for i in range(8)]
    comps += [_comp(10 + i, "w", o, winner="w") for i, o in enumerate("xyz" * 3)]
    comps += [_comp(30 + i, o, "z", winner=o) for i, o in enumerate("xy" * 4)]
    res = results(items, comps, top_n=2)
    p = {e["item_id"]: e["p_top_n"] for e in res["leaderboard"]}
    assert abs(p["x"] - p["y"]) < 0.1 and 0.3 < p["x"] < 0.7 and p["x"] + p["y"] == pytest.approx(1, abs=0.02)


def test_the_ties_check():
    base = {"decided": 90, "first_position_win_rate": 0.5, "split_half_reliability": 0.9, "n_items": 20}
    assert "ties" not in {c["key"] for c in judge_checks({**base, "ties": 0, "tie_rate": 0.0})["checks"]}
    few = judge_checks({**base, "ties": 5, "tie_rate": 5 / 95, "nudged": 9})
    assert few["checks"][0]["key"] == "ties" and few["checks"][0]["grade"] == "good"
    assert "5 of 95" in few["checks"][0]["note"]
    many = judge_checks({**base, "ties": 40, "tie_rate": 40 / 130, "nudged": 50})
    assert many["grade"] == "poor" and "near-identical" in many["line"] and many["line"].count(":") == 1


def test_the_summary_says_ties_not_add_rounds():
    items = [Item(k, k) for k in "abcdefgh"]
    comps = [_comp(i, a, b, tie=(i % 2 == 0), winner=None if i % 2 == 0 else a)
             for i, (a, b) in enumerate(("abcdefgh"[k % 8], "abcdefgh"[(k + 1) % 8]) for k in range(32))]
    res = results(items, comps)
    s = summarize(res["leaderboard"], res["diagnostics"])
    assert "Add rounds" not in s


def test_a_saved_run_from_another_judge_setup_is_refused(tmp_path):
    judge = Scripted(lambda n, user: '{"winner": "A"}')
    store = SQLiteStore(tmp_path / "old.db")
    old = Comparison(id="r1-p1-a", round=1, pair_id=1, item_a="a", item_b="b", status="done", winner_item="a",
                     fingerprint="0123456789abcdef")
    store.add("run", [old])
    with pytest.raises(RunError) as err:
        asyncio.run(run_ranking([Item("a", "x"), Item("b", "y")], "Q?", judge, RankConfig(rounds=1), store=store))
    assert err.value.code == "state_mismatch"


def test_saved_comparisons_keep_tie_and_nudged(tmp_path):
    store = SQLiteStore(tmp_path / "s.db")
    store.add("r", [_comp(0, "x", "y", tie=True)])
    c = store.load("r")[0]
    assert c.tie and not c.nudged
    assert json.loads(json.dumps(c.as_rating_row()))["tie"] is True
