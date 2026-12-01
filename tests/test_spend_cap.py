from __future__ import annotations

import pytest

from supposing import Item, RankConfig, next_action, plan_round, run_ranking
from supposing.providers import MockProvider


class Priced(MockProvider):
    """The mock judge, billed at a fixed price per call."""

    def __init__(self, price: float, **kw):
        super().__init__(**kw)
        self.price = price

    async def complete(self, system, user):
        out = await super().complete(system, user)
        out.cost_usd = self.price
        return out


ITEMS = [Item(id="d%02d" % i, text="Doc %d [[q=%.2f]]" % (i, i / 20)) for i in range(20)]


@pytest.mark.parametrize("concurrency", [1, 8, 32])
async def test_spend_never_passes_the_cap(concurrency):
    provider = Priced(0.01)
    ranking = await run_ranking(ITEMS, "Better?", provider, RankConfig(rounds=8, max_cost_usd=0.255),
                                concurrency=concurrency)
    assert ranking.cost_usd <= 0.255
    assert provider.calls == 25  # every affordable call was made, and no more
    assert ranking.note and ranking.note.startswith("Stopped by the spend cap") and ranking.stopped_by == "cost_cap"


async def test_free_providers_are_not_capped():
    ranking = await run_ranking(ITEMS[:6], "Better?", MockProvider(), RankConfig(rounds=2, max_cost_usd=0.01))
    assert ranking.note is None and len(ranking.comparisons) == 6


def test_next_action_stops_pending_calls_at_the_cap():
    cfg = RankConfig(rounds=2, max_cost_usd=0.05)
    comps, _ = plan_round(ITEMS[:12], [], cfg, 1)
    for c in comps[:5]:
        c.status, c.winner_item, c.attempts, c.cost_usd = "done", c.item_a, 1, 0.01
    action = next_action(comps, cfg, 12)
    assert action.kind == "done" and "spend cap" in (action.note or "") and action.stopped_by == "cost_cap"
    cfg_more = RankConfig(rounds=2, max_cost_usd=0.06)
    assert next_action(comps, cfg_more, 12).kind == "judge"


# --- sp-m1d.43: a spend cap is enforced or refused, never ignored -------------------------------------------------

class _Unpriced:
    name, model = "unpriced", "u"

    def __init__(self, reports_cost=None):
        self.calls = 0
        if reports_cost is not None:
            self.reports_cost = reports_cost

    async def complete(self, system, user):
        self.calls += 1
        import json as _json

        from supposing import Completion
        return Completion(text=_json.dumps({"reasoning": "r", "winner": "A"}), cost_usd=None)

    async def close(self):
        pass


def test_a_cap_on_a_judge_that_says_it_has_no_prices_is_refused_before_any_call():
    import pytest

    from supposing import RunError, rank
    p = _Unpriced(reports_cost=False)
    with pytest.raises(RunError) as exc:
        rank({"a": "x", "b": "y", "c": "z"}, "x", judge=p, max_cost_usd=0.01)
    assert exc.value.code == "cap_not_enforceable" and "max_calls" in (exc.value.hint or "") and p.calls == 0


def test_a_cap_stops_after_the_first_reply_without_a_price():
    import pytest

    from supposing import RunError, rank
    p = _Unpriced()
    docs = {"d%d" % i: "doc %d" % i for i in range(10)}
    with pytest.raises(RunError, match="cannot be enforced"):
        rank(docs, "x", judge=p, max_cost_usd=0.01)
    assert p.calls == 1


def test_a_cap_with_a_judge_function_is_refused():
    import pytest

    from supposing import RunError, rank
    with pytest.raises(RunError) as exc:
        rank({"a": "x", "b": "y"}, "x", judge=lambda a, b, r: "A", max_cost_usd=1)
    assert exc.value.code == "cap_not_enforceable"


def test_cli_max_cost_on_an_unpriced_judge_exits_2(tmp_path, capsys, monkeypatch):
    import json as _json

    from supposing.cli import main
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    for i in range(2):
        (tmp_path / ("%d.md" % i)).write_text("doc %d" % i)
    code = main(["rank", str(tmp_path), "--rubric", "x", "--judge", "anthropic", "--model", "claude-haiku-4-5",
                 "--max-cost", "0.5", "--dry-run", "--json"])
    assert code == 2
    err = _json.loads(capsys.readouterr().out)["error"]
    assert err["code"] == "cap_not_enforceable" and "--max-calls" in err["hint"]
    code = main(["rank", str(tmp_path), "--rubric", "x", "--judge", "mock", "--max-cost", "0.5", "--dry-run"])
    assert code == 0


class _PricedButRefusesOne:
    """An OpenRouter-like judge: every reply carries a price, but the first request is refused (no reply)."""
    name, model = "priced", "p"

    def __init__(self):
        self.calls = 0

    async def complete(self, system, user):
        import json as _json

        from supposing import Completion
        from supposing.providers import ProviderError
        self.calls += 1
        if self.calls == 1:
            raise ProviderError("HTTP 403: input flagged", retryable=False)
        return Completion(text=_json.dumps({"reasoning": "r", "winner": "A"}), cost_usd=0.001, prompt_tokens=10)

    async def close(self):
        pass


def test_a_refused_call_with_no_reply_does_not_make_a_priced_judge_uncappable():
    from supposing import rank
    p = _PricedButRefusesOne()
    docs = {"d%d" % i: "doc %d" % i for i in range(6)}
    ranking = rank(docs, "x", judge=p, max_cost_usd=1.0, rounds=2, concurrency=1)
    assert ranking.failed == 1 and p.calls > 3 and ranking.stopped_by is None


def test_rows_without_a_call_count_still_price_the_cap():
    """The hosted worker's rows carry attempts, not calls: the dearest call must still be known (sp-m1d.46)."""
    from supposing.ranking import Comparison, call_cost, calls_made
    rows = [Comparison(id="c%d" % i, round=1, pair_id=i, item_a="a", item_b="b", status="done", attempts=1,
                       cost_usd=0.01) for i in range(3)]
    assert call_cost(rows) == 0.01 and calls_made(rows) == 3
