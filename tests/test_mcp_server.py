"""The stdio MCP server in local mode: the engine ranks in-process with the mock judge."""
from __future__ import annotations

import sys

import pytest

pytest.importorskip("mcp")

from mcp import Client, StdioServerParameters  # noqa: E402

from supposing.mcp_server import LocalBackend, build_server  # noqa: E402

MOCK = "mock"


def text(res) -> str:
    return res.content[0].text


def local() -> Client:
    return Client(build_server(LocalBackend()), raise_exceptions=True)


async def test_same_tools_as_the_hosted_server():
    """The ranking tools are the hosted server's; the simulation tools (supposing.mcp_sim) are this server's own."""
    from supposing.cli.sim import SIM_TOOLS

    async with local() as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert set(tools) - set(SIM_TOOLS) == {"list_samples", "rank_documents", "get_run", "cancel_run", "get_results",
                                               "compare_options"}
        from supposing import __version__
        assert client.server_info.version == __version__
        assert "folder" in tools["rank_documents"].input_schema["properties"]
        for name, read_only in (("list_samples", True), ("rank_documents", False), ("compare_options", False), ("get_run", True),
                                ("get_results", True)):
            a = tools[name].annotations
            assert tools[name].title and a is not None and a.destructive_hint is False, name
            assert (a.read_only_hint, a.idempotent_hint, a.open_world_hint) == (read_only, read_only, False), name
        c = tools["cancel_run"].annotations
        assert c is not None and (c.read_only_hint, c.destructive_hint, c.idempotent_hint) == (False, False, True)


async def test_compare_options_locally():
    async with local() as client:
        options = ["Vague. [[q=0.1]]", "Clear and specific. [[q=0.9]]", "Okay. [[q=0.5]]", "Fine. [[q=0.3]]"]
        res = await client.call_tool("compare_options", {"rubric": "Which is clearest?", "options": options,
                                                         "judge": MOCK})
        assert not res.is_error, text(res)
        data = res.structured_content
        assert data["final"] and data["run"]["status"] == "done"
        assert data["run"]["calls"]["done"] == 48  # 4 options: 8 verdicts per pair
        assert data["ranking"]["leaderboard"][0]["title"] == "option 2" and data["winner"] == "option 2"
        assert text(res).startswith("option 2 wins: the judge preferred it in ")
        res = await client.call_tool("compare_options", {"rubric": "Which is clearest?", "options": options,
                                                         "judge": MOCK, "both_orders": True})
        assert res.structured_content["run"]["calls"]["done"] == 48  # already both orders: the same


async def test_rank_a_sample():
    async with local() as client:
        listed = await client.call_tool("list_samples", {})
        ids = [s["id"] for s in listed.structured_content["data"]]
        assert "stories" in ids and text(listed).startswith("%d samples: " % len(ids))
        est = await client.call_tool("rank_documents", {"sample": "stories", "judge": MOCK, "estimate_only": True})
        assert not est.is_error, text(est)
        assert est.structured_content["estimate"]["n_items"] == listed.structured_content["data"][ids.index(
            "stories")]["n_items"]
        run = await client.call_tool("rank_documents", {"sample": "stories", "judge": MOCK, "rounds": 2})
        assert run.structured_content["run"]["ranking"]["rubric"] == listed.structured_content["data"][ids.index(
            "stories")]["rubric"]  # the sample's own rubric
        res = await client.call_tool("rank_documents", {"sample": "nope", "judge": MOCK})
        assert res.is_error and "sample_not_found" in text(res) and "list_samples" in text(res)
        res = await client.call_tool("rank_documents", {"items": [{"title": "a", "text": "a"}] * 2, "judge": MOCK})
        assert res.is_error and "rubric" in text(res)


async def test_rank_a_folder_then_poll(tmp_path):
    async with local() as client:
        for i in range(6):
            (tmp_path / ("doc%d.md" % i)).write_text("Doc %d [[q=%.2f]]" % (i, i / 6))
        (tmp_path / "notes.pdf").write_bytes(b"%PDF")
        est = await client.call_tool("rank_documents", {"rubric": "Which is better?", "folder": str(tmp_path),
                                                        "judge": MOCK, "rounds": 3, "estimate_only": True})
        assert text(est).startswith("Estimate: 6 items, 9 judge calls, free"), text(est)
        assert est.structured_content["skipped_files"][0]["path"] == "notes.pdf"
        started = await client.call_tool("rank_documents", {"rubric": "Which is better?", "judge": MOCK, "rounds": 3,
                                                            "dataset_id": est.structured_content["dataset_id"]})
        run_id = started.structured_content["run"]["id"]
        for _ in range(200):
            run = await client.call_tool("get_run", {"run_id": run_id})
            if run.structured_content["run"]["status"] == "done":
                break
        assert text(run).startswith("Run %s is done: 9 of 9 judge calls done" % run_id)
        res = await client.call_tool("get_results", {"run_id": run_id, "top": 2})
        assert res.structured_content["final"] and len(res.structured_content["ranking"]["leaderboard"]) == 2
        assert res.structured_content["ranking"]["leaderboard"][0]["title"] == "doc5.md"


async def test_errors_say_what_to_do_next(monkeypatch):
    async with local() as client:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        res = await client.call_tool("compare_options", {"rubric": "x", "options": ["a", "b"]})
        assert res.is_error and "provider_unavailable" in text(res) and "mock" in text(res)
        res = await client.call_tool("get_run", {"run_id": "00000000-0000-0000-0000-000000000000"})
        assert res.is_error and "run_not_found" in text(res)
        res = await client.call_tool("get_run", {"run_id": "../api-keys"})  # ids are UUIDs, never path text
        assert res.is_error and "uuid" in text(res).lower()
        res = await client.call_tool("rank_documents", {"rubric": "x", "folder": "/no/such/folder"})
        assert res.is_error and "not_a_folder" in text(res)
        res = await client.call_tool("compare_options", {"rubric": "x", "options": ["a", "b"], "judge": "fast"})
        assert res.is_error and "invalid_request" in text(res) and "balanced" in text(res)


async def test_runs_over_real_stdio(tmp_path):
    env = {"SUPPOSING_CONFIG": str(tmp_path / "none.json"), "PATH": "/usr/bin:/bin"}
    params = StdioServerParameters(command=sys.executable, args=["-m", "supposing.mcp_server"], env=env)
    async with Client(params) as c:
        res = await c.call_tool("compare_options", {"rubric": "x", "options": ["a [[q=0.2]]", "b [[q=0.8]]"],
                                                    "judge": MOCK})
    assert not res.is_error, text(res)
    assert res.structured_content["ranking"]["leaderboard"][0]["title"] == "option 2"


async def test_context_and_examples_reach_the_local_judge(monkeypatch):
    from supposing import mcp_server
    from supposing.providers import make_provider as real_make

    seen: list[str] = []
    real = real_make({"provider": "mock"})

    class Spy:
        name, model = "mock", "mock"

        async def complete(self, system, user):
            seen.append(user)
            return await real.complete(system, user)

        async def close(self):
            await real.close()

    monkeypatch.setattr(mcp_server, "make_provider", lambda spec: Spy())
    async with local() as client:
        res = await client.call_tool("compare_options", {
            "rubric": "Which is clearer?", "options": ["a [[q=0.2]]", "b [[q=0.8]]"], "judge": MOCK,
            "context": "BRIEF-MARK: for nurses", "examples": [{"a": "EX-A", "b": "EX-B", "winner": "A"}]})
    assert not res.is_error, text(res)
    assert seen and "BRIEF-MARK" in seen[0] and "EX-A" in seen[0]


async def test_cloud_mode_sends_context_and_examples():
    from supposing.mcp_server import CloudBackend, RunSpec

    kw = CloudBackend._kw(RunSpec("d", "r", context="brief", examples=[{"a": "x", "b": "y", "winner": "A"}]))
    assert kw["context"] == "brief" and kw["examples"][0]["winner"] == "A"


@pytest.mark.parametrize("n,calls", [(2, 8), (3, 24), (4, 48), (5, 20), (8, 56)])
def test_small_comparisons_judge_every_pair_enough(n, calls):
    from supposing.present import COMPARE_SMALL, COMPARE_VERDICTS_PER_PAIR, compare_calls, compare_settings

    s = compare_settings(n)
    assert compare_calls(n) == calls and s["both_orders"]
    if n <= COMPARE_SMALL:
        assert s["rounds"] * 2 == COMPARE_VERDICTS_PER_PAIR


def test_the_winning_count_follows_the_binomial():
    from supposing.present import head_to_head, wins_needed

    assert [wins_needed(m) for m in (4, 6, 8, 10, 12)] == [None, 6, 7, 9, 10]
    titles = {"a": "option 1", "b": "option 2", "c": "option 3"}

    def calls(*records):
        out = []
        for x, y, xw, yw in records:
            out += [{"item_a": x, "item_b": y, "winner_item": x}] * xw + [{"item_a": y, "item_b": x, "winner_item": y}] * yw
        return out

    h = head_to_head(calls(("a", "b", 7, 1), ("a", "c", 8, 0), ("b", "c", 5, 3)), titles)
    assert h["winner"] == "option 1"
    assert h["line"] == ("option 1 wins: the judge preferred it in 7 of 8 calls against option 2 and 8 of 8 calls "
                         "against option 3.")
    h = head_to_head(calls(("a", "b", 6, 2), ("a", "c", 8, 0), ("b", "c", 8, 0)), titles)
    assert h["winner"] is None and h["line"] == (
        "No clear winner: the judge did not separate option 1 and option 2 (option 1 won 6 of 8, which a judge with no "
        "preference gives about 1 time in 3). Show both.")
    h = head_to_head(calls(("a", "b", 4, 4)), {"a": "option 1", "b": "option 2"})
    assert h["line"] == "No clear winner: the judge did not separate option 1 and option 2 (4 of 8 each). Show both."


async def test_two_options_with_a_decisive_judge_name_a_winner():
    async with local() as client:
        res = await client.call_tool("compare_options", {"rubric": "Which is better?", "judge": MOCK,
                                                         "options": ["Clear. [[q=0.95]]", "Vague. [[q=0.05]]"]})
    data = res.structured_content
    assert data["run"]["calls"]["done"] == 8 and data["winner"] == "option 1"
    assert text(res).startswith("option 1 wins: the judge preferred it in 8 of 8 calls against option 2.")
    assert data["head_to_head"] == [{"a": "option 1", "b": "option 2", "a_wins": 8, "b_wins": 0}]


async def test_three_options_and_a_split_judge(monkeypatch):
    async with local() as client:
        res = await client.call_tool("compare_options", {"rubric": "Which is better?", "judge": MOCK, "options": [
            "Best. [[q=0.95]]", "Middle. [[q=0.5]]", "Worst. [[q=0.05]]"]})
        assert res.structured_content["run"]["calls"]["done"] == 24
        assert res.structured_content["winner"] == "option 1", text(res)

        # A judge that always prefers whichever text it reads first: every pair splits, so nobody wins.
        from supposing import mcp_server
        from supposing.providers import make_provider as real_make

        monkeypatch.setattr(mcp_server, "make_provider", lambda spec: real_make(
            {"provider": "mock", "position_bias": 50.0}))
        res = await client.call_tool("compare_options", {"rubric": "Which is better?", "judge": MOCK,
                                                         "options": ["One. [[q=0.5]]", "Two. [[q=0.5]]"]})
    assert res.structured_content["winner"] is None
    assert text(res).startswith("No clear winner: the judge did not separate option 1 and option 2 (4 of 8 each).")


def _simulate(n: int, p_best: float, runs: int, seed: int) -> float:
    """How often the head-to-head rule names option 1, when the judge prefers option 1 over each other option with
    probability p_best (and is indifferent between the others), over the planned compare_options design."""
    import random

    from supposing.present import compare_settings, head_to_head

    rng = random.Random(seed)
    s = compare_settings(n)
    per_pair = s["rounds"] * (2 if s["both_orders"] else 1)
    ids = ["o%d" % i for i in range(n)]
    titles = {x: "option %d" % (i + 1) for i, x in enumerate(ids)}
    named = 0
    for _ in range(runs):
        calls = []
        for i, x in enumerate(ids):
            for y in ids[i + 1:]:
                p = p_best if x == "o0" else 0.5
                calls += [{"item_a": x, "item_b": y, "winner_item": x if rng.random() < p else y} for _ in range(per_pair)]
        named += head_to_head(calls, titles)["winner"] == "option 1"
    return named / runs


@pytest.mark.parametrize("n", [2, 3, 4])
def test_an_indifferent_judge_rarely_gets_a_winner(n):
    from supposing.present import COMPARE_FALSE_WINNER, head_to_head  # noqa: F401

    false_winner = sum(_simulate(n, 0.5, 2000, seed) for seed in range(3)) / 3 * n  # any option, not just option 1
    assert false_winner <= COMPARE_FALSE_WINNER


@pytest.mark.parametrize("n,at_least", [(2, 0.7), (3, 0.6), (4, 0.5)])
def test_a_nine_in_ten_judge_usually_finds_the_winner_and_a_decisive_one_always(n, at_least):
    assert _simulate(n, 0.9, 1000, seed=7) >= at_least
    assert _simulate(n, 1.0, 50, seed=7) == 1.0


async def test_compare_options_estimates_first():
    async with local() as client:
        res = await client.call_tool("compare_options", {"rubric": "x", "options": ["a", "b", "c"], "judge": MOCK,
                                                         "estimate_only": True})
    assert text(res).startswith("Estimate: 3 items, 24 judge calls, free") and "run" not in res.structured_content

