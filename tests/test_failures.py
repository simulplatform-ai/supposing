"""Failure handling: one refused request costs one comparison (sp-m1d.42, sp-7en), caps count model calls
(sp-m1d.46), odd provider replies are ProviderErrors (sp-m1d.45), rate limits are waited out (sp-m1d.55)."""
from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest

from supposing import Item, ProviderError, RankConfig, RunError, judge_pair, rank, run_ranking
from supposing.cli import main
from supposing.judge import apply_error
from supposing.providers import AnthropicProvider, Completion, OpenAICompatProvider
from supposing.ranking import Comparison

DOCS = {"d%d" % i: "document %d [[q=%.2f]]" % (i, i / 10) for i in range(10)}


class Scripted:
    """A provider whose reply is decided by a function of the prompt."""

    name, model = "scripted", "s"

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    async def complete(self, system, user):
        self.calls += 1
        out = self.reply(user, self.calls)
        if isinstance(out, Exception):
            raise out
        return out if isinstance(out, Completion) else Completion(text=out, cost_usd=0.001)

    async def close(self):
        pass


def _a(user, n):
    return json.dumps({"reasoning": "r", "winner": "A"})


def test_a_refused_document_fails_only_its_comparisons():
    def reply(user, n):
        if "document 3 " in user:
            return ProviderError("HTTP 403: input flagged", retryable=False)
        return _a(user, n)

    r = rank(DOCS, "x", judge=Scripted(reply), rounds=4)
    failed = [c for c in r.comparisons if c.status == "failed"]
    assert failed and all("d3" in (c.item_a, c.item_b) for c in failed)
    assert all(c.error == "HTTP 403: input flagged" for c in failed)
    assert all(c.status == "done" for c in r.comparisons if "d3" not in (c.item_a, c.item_b))
    assert len(r.leaderboard) == 10 and r.stopped_by is None


def test_a_fatal_error_stops_the_run_at_once():
    p = Scripted(lambda u, n: ProviderError("HTTP 401: bad key", fatal=True))
    with pytest.raises(RunError, match="bad key") as exc:
        rank(DOCS, "x", judge=p, concurrency=1)
    assert exc.value.code == "judge_unavailable"
    assert p.calls == 1


def test_a_judge_refusing_everything_stops_after_a_few_comparisons():
    p = Scripted(lambda u, n: ProviderError("HTTP 400: bad request body", retryable=False))
    with pytest.raises(RunError, match="first 5 comparisons all failed") as exc:
        rank(DOCS, "x", judge=p)
    assert exc.value.code == "judge_failing"
    assert p.calls == 5


def test_one_failed_retry_batch_does_not_abort_a_run():
    """sp-7en: a judge unreadable now and then; the leftovers of a round all failing must not end the run."""
    import hashlib

    def reply(user, n):  # some pairs are never readable, in either order or on a re-ask
        return "no idea" if hashlib.sha256(user.encode()).digest()[0] % 6 == 0 else _a(user, n)

    r = rank(DOCS, "x", judge=Scripted(reply), rounds=8, concurrency=1)
    assert r.stopped_by is None and any(c.status == "failed" for c in r.comparisons)


def test_a_judge_that_stops_working_ends_the_run_with_its_ranking():
    def reply(user, n):
        return _a(user, n) if n <= 10 else ProviderError("HTTP 400: nope", retryable=False)

    r = rank(DOCS, "x", judge=Scripted(reply), rounds=8, concurrency=1)
    assert r.stopped_by == "failures" and "every comparison in it failed" in (r.note or "")
    assert len(r.leaderboard) == 10


def test_max_calls_counts_model_calls_for_a_tie_only_judge():
    p = Scripted(lambda u, n: json.dumps({"reasoning": "same", "winner": "tie"}))
    r = rank(DOCS, "x", judge=p, max_calls=5)
    assert p.calls == 5
    assert sum(c.calls for c in r.comparisons) == 5 and r.stopped_by == "call_cap"


def test_an_unreadable_judge_makes_at_most_two_calls_per_comparison():
    p = Scripted(lambda u, n: "I cannot decide.")
    with pytest.raises(RunError):
        rank(DOCS, "x", judge=p, concurrency=1)
    assert p.calls == 10  # five comparisons, two calls each


def test_cost_of_the_first_reply_is_kept_when_the_re_ask_fails():
    def reply(user, n):
        if n == 1:
            return Completion(text=json.dumps({"winner": "tie"}), prompt_tokens=100, completion_tokens=10, cost_usd=0.01)
        return ProviderError("HTTP 503: down")

    p = Scripted(reply)
    comp = Comparison(id="c", round=1, pair_id=1, item_a="a", item_b="b")
    with pytest.raises(ProviderError) as exc:
        asyncio.run(judge_pair(p, "x", "a", "b"))
    apply_error(comp, exc.value)
    assert (comp.cost_usd, comp.prompt_tokens, comp.calls, comp.status) == (0.01, 100, 2, "pending")


def test_tokens_are_summed_over_retries_like_cost():
    replies = iter(["unreadable"])

    def reply(user, n):
        return Completion(text=next(replies, _a(user, n)), prompt_tokens=10, completion_tokens=5, cost_usd=0.002)

    r = asyncio.run(run_ranking([Item("a", "aa"), Item("b", "bb")], "x", Scripted(reply), RankConfig(rounds=2)))
    for c in r.comparisons:
        assert c.prompt_tokens == 10 * c.calls and c.cost_usd == pytest.approx(0.002 * c.calls)


def _provider(handler, cls=OpenAICompatProvider):
    if cls is AnthropicProvider:
        p = AnthropicProvider("m", api_key="k", max_attempts=2)
    else:
        p = OpenAICompatProvider("m", base_url="https://example.test/v1", max_attempts=2)
    p._client = httpx.AsyncClient(base_url=p.base_url, transport=httpx.MockTransport(handler))
    return p


@pytest.mark.parametrize("body", ["<html>gateway</html>", json.dumps({"choices": []}),
                                  json.dumps({"error": "overloaded"}), json.dumps([1, 2]),
                                  json.dumps({"choices": [{"error": {"message": "upstream died"}}]})])
def test_odd_200_bodies_are_retryable_provider_errors(body, monkeypatch):
    monkeypatch.setattr("supposing.providers.openai_compat.backoff", lambda attempt: 0)
    p = _provider(lambda req: httpx.Response(200, text=body))
    with pytest.raises(ProviderError) as exc:
        asyncio.run(p.complete("s", "u"))
    assert exc.value.retryable and not exc.value.fatal


def test_anthropic_odd_200_and_error_message(monkeypatch):
    monkeypatch.setattr("supposing.providers.anthropic.backoff", lambda attempt: 0)
    p = _provider(lambda req: httpx.Response(200, text="<html>"), AnthropicProvider)
    with pytest.raises(ProviderError) as exc:
        asyncio.run(p.complete("s", "u"))
    assert exc.value.retryable
    p = _provider(lambda req: httpx.Response(404, json={"type": "error", "error": {"type": "not_found_error",
                                                                                  "message": "model: m"}}),
                  AnthropicProvider)
    with pytest.raises(ProviderError) as exc:
        asyncio.run(p.complete("s", "u"))
    assert str(exc.value) == "HTTP 404: model: m" and exc.value.fatal


@pytest.mark.parametrize("status,fatal,retryable", [(400, False, False), (403, False, False), (413, False, False),
                                                    (401, True, False), (402, True, False), (404, True, False),
                                                    (500, False, True)])
def test_status_scope(status, fatal, retryable, monkeypatch):
    monkeypatch.setattr("supposing.providers.openai_compat.backoff", lambda attempt: 0)
    p = _provider(lambda req: httpx.Response(status, json={"error": {"message": "why"}}))
    with pytest.raises(ProviderError) as exc:
        asyncio.run(p.complete("s", "u"))
    assert (exc.value.fatal, exc.value.retryable) == (fatal, retryable)


def test_a_cut_off_reply_is_not_asked_again_and_says_why():
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(200, json={"choices": [{"message": {"content": None}, "finish_reason": "length"}]})

    p = _provider(handler)
    p.max_tokens = 123
    with pytest.raises(RunError, match="cut off at max_tokens=123"):
        asyncio.run(run_ranking([Item("a", "aa"), Item("b", "bb")], "x", p, RankConfig(rounds=1)))
    assert len(calls) == 1


def test_retry_after_is_honoured_and_shared():
    seen: list[float] = []

    def handler(req):
        seen.append(time.monotonic())
        if len(seen) == 1:
            return httpx.Response(429, headers={"Retry-After": "0.3"}, json={"error": {"message": "slow down"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "{\"winner\": \"A\"}"}}]})

    p = _provider(handler)
    out = asyncio.run(p.complete("s", "u"))
    assert out.text and seen[1] - seen[0] >= 0.29


def test_cli_state_file_that_is_not_sqlite_is_a_usage_error(tmp_path, capsys):
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(3):
        (docs / ("%d.md" % i)).write_text("doc %d" % i)
    state = tmp_path / "notes.db"
    state.write_text("this is not a database, just some notes " * 50)
    code = main(["rank", str(docs), "--rubric", "x", "--judge", "mock", "--state", str(state), "--json"])
    assert code == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "invalid_state_file"


def test_cli_unexpected_error_is_one_line_and_json(tmp_path, capsys, monkeypatch):
    import supposing.cli.local as local

    def boom(args):
        raise ZeroDivisionError("oops")

    monkeypatch.setattr(local, "read_items", boom)
    code = main(["rank", str(tmp_path), "--rubric", "x", "--judge", "mock", "--json"])
    assert code == 1
    err = json.loads(capsys.readouterr().out)["error"]
    assert err["code"] == "internal_error" and "ZeroDivisionError: oops" in err["message"]
    code = main(["rank", str(tmp_path), "--rubric", "x", "--judge", "mock"])
    assert code == 1
    assert "unexpected error: ZeroDivisionError: oops" in capsys.readouterr().err


# --- sp-m1d.55: the rest of provider reliability -------------------------------------------------------------------

def test_fingerprint_tells_endpoints_samplings_and_lambdas_apart():
    from supposing.judge import run_fingerprint
    from supposing.providers.openai_compat import OpenAICompatProvider

    def fp(judge):
        return run_fingerprint("x", judge, False, 100)

    a = OpenAICompatProvider("m", base_url="http://localhost:1/v1")
    b = OpenAICompatProvider("m", base_url="http://localhost:2/v1")
    c = OpenAICompatProvider("m", base_url="http://localhost:1/v1", temperature=0.7)
    assert len({fp(a), fp(b), fp(c)}) == 3
    assert fp(a) == fp(OpenAICompatProvider("m", base_url="http://localhost:1/v1"))
    assert fp(lambda x, y, r: "A") != fp(lambda x, y, r: "B")


def test_failed_calls_wait_before_they_go_round_again(monkeypatch):
    import asyncio as _asyncio

    from supposing import rank
    from supposing.providers import ProviderError
    from supposing.providers.mock import MockProvider

    class Flaky(MockProvider):
        retry_pause = 0.5

        def __init__(self):
            super().__init__()
            self.n = 0

        async def complete(self, system, user):
            self.n += 1
            if self.n == 1:
                raise ProviderError("HTTP 503: busy")
            return await super().complete(system, user)

    waits = []
    real = _asyncio.sleep

    async def sleep(s, *a, **k):
        if s >= 0.5:
            waits.append(s)
        return await real(0)

    monkeypatch.setattr("supposing.runner.asyncio.sleep", sleep)
    ranking = rank({"a": "x", "b": "y", "c": "z", "d": "w"}, "r", judge=Flaky(), rounds=1, concurrency=1)
    assert ranking.failed == 0 and waits == [0.5]


def test_claude_cli_timeout_is_a_provider_error_and_leaves_no_process(tmp_path, monkeypatch):
    """asyncio.TimeoutError is not the builtin TimeoutError before Python 3.11; the process is killed and reaped."""
    import asyncio as _asyncio
    import os
    import stat

    import pytest as _pytest

    from supposing.providers import ProviderError
    from supposing.providers.claude_cli import ClaudeCLIProvider
    fake = tmp_path / "claude"
    fake.write_text("#!/bin/sh\necho $$ > %s/pid\nexec sleep 30\n" % tmp_path)
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    p = ClaudeCLIProvider(binary=str(fake), timeout=0.5)
    real_sleep = _asyncio.sleep

    async def no_wait(s, *a, **k):  # the pause between the CLI's own attempts
        return await real_sleep(0)

    monkeypatch.setattr("supposing.providers.claude_cli.asyncio.sleep", no_wait)

    async def go():
        with _pytest.raises(ProviderError, match="timed out"):
            await p.complete("s", "u")
        await p.close()

    _asyncio.run(go())
    with _pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), 0)
    assert not os.path.exists(p._cwd)
