from __future__ import annotations

import io
import json
import stat
from functools import partial

import pytest
from fake_api import KEY, FakeAPI

from supposing.cli import main
from supposing.cloud import Client, config_path


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPPOSING_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.delenv("SUPPOSING_API_KEY", raising=False)
    monkeypatch.setenv("SUPPOSING_API_URL", "http://fake")
    monkeypatch.setattr("supposing.cloud.client.time.sleep", lambda s: None)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))  # not a terminal: never prompt
    monkeypatch.setattr("supposing.cli.preflight.check", lambda *a, **k: None)  # no network: test_preflight.py covers it


@pytest.fixture
def api(monkeypatch):
    fake = FakeAPI(polls_until_done=2)
    fake_client = partial(Client, transport=fake.transport())
    for where in ("supposing.cli.cloud.Client", "supposing.cli.billing.Client", "supposing.cloud.Client"):
        monkeypatch.setattr(where, fake_client)
    return fake


@pytest.fixture
def docs(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    for i, q in enumerate([0.9, 0.5, 0.1]):
        (d / ("doc%d.md" % i)).write_text("Document %d [[q=%s]]" % (i, q))
    return d


def run_cli(capsys, *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_login_saves_key_mode_600(api, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(KEY + "\n"))
    code, out, _ = run_cli(capsys, "login", "--json")
    assert code == 0 and json.loads(out)["org_name"] == "Test"
    assert stat.S_IMODE(config_path().stat().st_mode) == 0o600
    assert KEY not in out  # the key is never printed
    code, out, _ = run_cli(capsys, "whoami", "--json")
    assert code == 0 and json.loads(out)["key_from"] == str(config_path())
    assert run_cli(capsys, "logout")[0] == 0 and not config_path().exists()


def test_login_rejects_bad_key(api, capsys):
    code, out, _ = run_cli(capsys, "login", "--api-key", "sp_wrong", "--json")
    assert code == 3 and json.loads(out)["error"]["code"] == "unauthorized"
    assert not config_path().exists()


def test_no_key_says_what_to_do(api, capsys):
    code, out, err = run_cli(capsys, "datasets", "list")
    assert code == 3 and "supposing login" in err and out == ""


def test_run_from_folder_end_to_end(api, docs, capsys, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    code, out, err = run_cli(capsys, "run", str(docs), "--rubric", "Better?", "--judge", "mock", "--rounds", "2",
                             "--json")
    assert code == 0, err
    doc = json.loads(out)
    assert set(doc) == {"run", "estimate", "results", "skipped"} and doc["skipped"] == []
    assert doc["estimate"]["cost_usd"]["max"] == 0
    assert doc["run"]["status"] == "done" and doc["run"]["ranking"] == {"rubric": "Better?", "rounds": 2,
                                                                                 "both_orders": False}
    assert doc["results"]["summary"] and doc["results"]["ranking"]["leaderboard"][0]["source_id"] == "doc0.md"
    sent_req = next(r for r in api.requests if r.url.path == "/v1/runs")
    sent = json.loads(sent_req.content)
    assert sent["judge"] == "mock" and sent["type"] == "ranking"
    assert sent_req.headers["supposing-source"] == "cli"

    code, out, _ = run_cli(capsys, "results", doc["run"]["id"])
    assert code == 0 and out.startswith("doc0 ranks first.") and "doc0 [doc0.md]" in out and "could be" in out


def test_run_and_rank_print_the_same_shape(api, docs, capsys, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    flags = ["--rubric", "Better?", "--judge", "mock", "--rounds", "2", "--json"]
    _, cloud_out, _ = run_cli(capsys, "run", str(docs), *flags)
    code, local_out, _ = run_cli(capsys, "rank", str(docs), *flags)
    assert code == 0
    cloud_doc, local_doc = json.loads(cloud_out), json.loads(local_out)
    assert set(cloud_doc) == set(local_doc)
    assert set(cloud_doc["results"]) == set(local_doc["results"])
    assert set(cloud_doc["results"]["ranking"]) == set(local_doc["results"]["ranking"])
    entry = set(local_doc["results"]["ranking"]["leaderboard"][0])
    assert {"item_id", "title", "rank", "rank_lo", "rank_hi", "rating", "rating_lo", "rating_hi"} <= entry
    assert local_doc["results"]["ranking"]["leaderboard"][0]["title"] == "doc0.md"


def test_paid_run_needs_yes(api, docs, capsys, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    real = api.handle

    def priced(req):
        resp = real(req)
        if req.url.path == "/v1/runs/estimate":
            body = {**resp.json(), "cost_usd": {"max": 0.42, "min": 0.1, "expected": None, "per_call": None},
                    "billed": False, "held_usd": None}  # unbilled, priced (our key in development)
            return type(resp)(200, json=body)
        return resp
    api.handle = priced
    code, out, _ = run_cli(capsys, "run", str(docs), "--rubric", "Better?", "--json")
    err = json.loads(out)["error"]
    assert code == 7 and err["code"] == "confirmation_required" and "--yes" in err["hint"]
    assert not api.runs  # nothing started
    code, _, stderr = run_cli(capsys, "run", str(docs), "--rubric", "Better?", "--yes")
    assert code == 0 and "$0.10 to $0.42" in stderr and len(api.runs) == 1


def test_dry_run_starts_nothing(api, docs, capsys, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    code, out, _ = run_cli(capsys, "run", str(docs), "--rubric", "Better?", "--dry-run", "--json")
    assert code == 0 and json.loads(out)["estimate"]["calls"]["max"] == 12 and not api.runs


def test_both_orders_doubles_the_calls(api, docs, capsys, monkeypatch):
    flags = ["--rubric", "Better?", "--judge", "mock", "--rounds", "2", "--dry-run", "--json"]
    once = json.loads(run_cli(capsys, "rank", str(docs), *flags)[1])["estimate"]["calls"]["max"]
    twice = json.loads(run_cli(capsys, "rank", str(docs), *flags, "--both-orders")[1])["estimate"]["calls"]["max"]
    assert twice == 2 * once
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    for extra, sent in (([], False), (["--both-orders"], True)):  # always sent: the API's default never decides
        run_cli(capsys, "run", str(docs), *flags, *extra)
        body = json.loads(next(r for r in reversed(api.requests) if r.url.path == "/v1/runs/estimate").content)
        assert body["ranking"]["both_orders"] is sent


def test_judge_levels_model_ids_and_providers(api, docs, capsys, monkeypatch):
    def local(*flags: str) -> tuple[int, dict]:
        code, out, _ = run_cli(capsys, "rank", str(docs), "--rubric", "x", "--dry-run", "--json", *flags)
        return code, json.loads(out)

    assert local()[1]["estimate"]["judge"] == {"provider": "openrouter", "model": "anthropic/claude-haiku-5.5",
                                               "level": "quick"}
    assert local("--judge", "thorough")[1]["estimate"]["judge"]["model"] == "anthropic/claude-opus-5.5"
    assert local("--judge", "openai/gpt-6-luna")[1]["estimate"]["judge"] == {
        "provider": "openrouter", "model": "openai/gpt-6-luna", "level": None}
    assert local("--judge", "claude_cli", "--model", "sonnet")[1]["estimate"]["judge"]["model"] == "sonnet"
    for flags in (["--judge", "fast"], ["--judge", "quick", "--model", "x"], ["--judge", "openai_compat"]):
        code, doc = local(*flags)
        assert code == 2 and doc["error"]["code"] == "invalid_judge" and doc["error"]["hint"], flags
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    for judge in ("balanced", "anthropic/claude-sonnet-5.5"):  # a level's own model id is sent as its level
        run_cli(capsys, "run", str(docs), "--rubric", "x", "--judge", judge, "--dry-run", "--json")
        body = json.loads(next(r for r in reversed(api.requests) if r.url.path == "/v1/runs/estimate").content)
        assert body["judge"] == "balanced"
    code, out, _ = run_cli(capsys, "run", str(docs), "--rubric", "x", "--judge", "anthropic", "--json")
    assert code == 2 and "supposing rank" in json.loads(out)["error"]["message"]  # local-only provider
    # The hosted API runs a level, never another model (2026-12-07): refused before anything is uploaded.
    sent = len(api.requests)
    code, out, _ = run_cli(capsys, "run", str(docs), "--rubric", "x", "--judge", "openai/gpt-6-luna", "--json")
    err = json.loads(out)["error"]
    assert code == 2 and err["code"] == "invalid_judge" and "level" in err["message"]
    assert "supposing rank" in err["message"] and len(api.requests) == sent


def test_models_lists_the_levels(api, capsys, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    code, out, _ = run_cli(capsys, "models")
    assert code == 0 and api.models_params == {}
    lines = out.splitlines()
    assert [ln.split()[0] for ln in lines[1:5]] == ["economy", "quick", "balanced", "thorough"]
    assert "Pass the judge column as --judge (default quick)" in out
    code, out, _ = run_cli(capsys, "models", "--dataset", "ds1", "--top-n", "3", "--json")
    assert code == 0 and [o["level"] for o in json.loads(out)["data"] if o["default"]] == ["quick"]
    assert api.models_params == {"dataset_id": "ds1", "top_n": "3"}
    for gone in ("--search", "--zdr", "--cheapest"):  # the API dropped q and filter (2026-12-07)
        code, out, _ = run_cli(capsys, "models", gone, "--json")
        assert code == 2 and json.loads(out)["error"]["code"] == "usage"


def test_local_comparisons_with_reasons(docs, capsys, tmp_path):
    state = tmp_path / "run.db"
    flags = ["--rubric", "Better?", "--judge", "mock", "--rounds", "2"]
    code, out, _ = run_cli(capsys, "rank", str(docs), *flags, "--with-comparisons", "--json")
    rows = json.loads(out)["comparisons"]
    assert code == 0 and rows and {"title_a", "title_b", "winner_item", "reasoning"} <= set(rows[0])
    assert all(r["reasoning"] for r in rows if r["status"] == "done")
    code, out, _ = run_cli(capsys, "rank", str(docs), *flags, "--with-comparisons")
    assert code == 0 and "round 1 · " in out and " · winner " in out
    code, out, _ = run_cli(capsys, "rank", str(docs), *flags, "--state", str(state))
    assert "supposing comparisons --state %s" % state in out
    code, out, _ = run_cli(capsys, "comparisons", "--state", str(state), "--json")
    doc = json.loads(out)
    assert code == 0 and doc["data"] and doc["run_id"] == str(docs.resolve())
    one = doc["data"][0]["item_a"]
    code, out, _ = run_cli(capsys, "comparisons", "--state", str(state), "--item", one, "--json")
    assert all(one in (r["item_a"], r["item_b"]) for r in json.loads(out)["data"])
    code, out, _ = run_cli(capsys, "comparisons", "--state", str(tmp_path / "none.db"), "--json")
    assert code == 4 and json.loads(out)["error"]["hint"]
    code, out, _ = run_cli(capsys, "comparisons", "--json")
    assert code == 2 and "--state" in json.loads(out)["error"]["hint"]


def test_run_with_comparisons(api, docs, capsys, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    code, out, _ = run_cli(capsys, "run", str(docs), "--rubric", "x", "--judge", "mock", "--with-comparisons", "--json")
    doc = json.loads(out)
    assert code == 0 and doc["comparisons"][0]["reasoning"] == "A is clearer."


def test_only_a_run_that_costs_money_asks_first(docs, capsys, monkeypatch):
    from supposing.providers import make_provider

    monkeypatch.setattr("supposing.cli.local.make_provider", lambda spec: make_provider({"provider": "mock"}))
    local = ["--judge", "openai_compat", "--model", "llama3.2", "--rounds", "1"]
    for url in ("http://localhost:11434/v1", "http://127.0.0.1:8000/v1", "http://gpu-box.local:11434/v1",
                "http://192.168.1.20:11434/v1"):
        code, out, err = run_cli(capsys, "rank", str(docs), "--rubric", "x", *local, "--base-url", url, "--json")
        assert code == 0, (url, out)
        assert json.loads(out)["estimate"]["cost_usd"]["max"] == 0
    code, _, err = run_cli(capsys, "rank", str(docs), "--rubric", "x", *local, "--base-url", "http://localhost:11434/v1")
    assert code == 0 and "no charge: a model on your own machine or network (localhost)" in err
    for flags, cap in ((["--judge", "openai_compat", "--model", "gpt-6", "--base-url", "https://api.openai.com/v1"],
                        "--max-calls"), (["--judge", "quick"], "--max-cost")):
        code, out, _ = run_cli(capsys, "rank", str(docs), "--rubric", "x", *flags, "--json")
        err = json.loads(out)["error"]
        # The hint offers only a cap that holds: an endpoint that reports no price is capped by calls.
        assert code == 7 and err["code"] == "confirmation_required" and cap in err["hint"], flags
        assert "price, which supposing does not know" in err["message"] and "input" in err["message"]
    code, out, _ = run_cli(capsys, "rank", str(docs), "--rubric", "x", "--judge", "quick", "--dry-run", "--json")
    est = json.loads(out)["estimate"]
    assert est["cost_usd"]["max"] is None and est["tokens"]["input"] > 0 and "OpenRouter" in est["cost_basis"]


def test_input_errors_say_what_was_found_and_left_out(capsys, tmp_path):
    d = tmp_path / "few"
    d.mkdir()
    (d / "a.md").write_text("only one")
    (d / "b.pdf").write_bytes(b"%PDF")
    (d / "c.md").write_text("  ")
    code, out, _ = run_cli(capsys, "rank", str(d), "--rubric", "x", "--judge", "mock", "--json")
    err = json.loads(out)["error"]
    assert code == 2 and err["code"] == "too_few_items" and err["message"].startswith("Only 1 item with text")
    assert "b.pdf (not .md, .txt or .html)" in err["hint"] and "c.md (empty)" in err["hint"]
    assert "supposing run" in err["hint"]  # PDFs are read in the cloud
    (d / "a.md").unlink()
    code, out, _ = run_cli(capsys, "rank", str(d), "--rubric", "x", "--judge", "mock", "--json")
    assert json.loads(out)["error"]["message"].startswith("No items with text")


def test_duplicates_are_flagged(capsys, tmp_path):
    d = tmp_path / "dups"
    d.mkdir()
    for name, text in (("a.md", "Same text."), ("b.md", "Same text.\n"), ("c.md", "Other.")):
        (d / name).write_text(text)
    code, _, err = run_cli(capsys, "rank", str(d), "--rubric", "x", "--judge", "mock", "--json")
    assert code == 0 and "Same text: a.md = b.md" in err


def test_context_examples_and_system_reach_the_judge(docs, capsys, tmp_path, monkeypatch):
    seen: list[tuple[str, str]] = []
    from supposing.providers import make_provider

    real = make_provider({"provider": "mock"})

    class Spy:
        name, model = "mock", "mock"

        async def complete(self, system, user):
            seen.append((system, user))
            return await real.complete(system, user)

        async def close(self):
            await real.close()

    monkeypatch.setattr("supposing.cli.local.make_provider", lambda spec: Spy())
    brief = tmp_path / "brief.md"
    brief.write_text("BRIEF: readers are nurses.")
    ex = tmp_path / "past.jsonl"
    ex.write_text(json.dumps({"a": "EXAMPLE-A", "b": "EXAMPLE-B", "winner": "A", "why": "shorter"}) + "\n")
    system = tmp_path / "system.md"
    system.write_text("You are a SYSTEM-MARK judge.\n{rules}\n{output_format}")
    code, out, err = run_cli(capsys, "rank", str(docs), "--rubric", "x", "--judge", "openai_compat", "--model", "m",
                             "--base-url", "http://localhost:1/v1", "--rounds", "1", "--context", str(brief),
                             "--examples", str(ex), "--system", str(system), "--json")
    assert code == 0, out
    sys_text, user = seen[0]
    assert "SYSTEM-MARK" in sys_text and "BRIEF: readers are nurses." in user and "EXAMPLE-A" in user
    code, _, _ = run_cli(capsys, "rank", str(docs), "--rubric", "x", "--judge", "mock", "--rounds", "1",
                         "--context", "plain words, not a file")
    assert code == 0
    bad = tmp_path / "bad.md"
    bad.write_text("no placeholders")
    code, out, _ = run_cli(capsys, "rank", str(docs), "--rubric", "x", "--judge", "mock", "--system", str(bad), "--json")
    assert code == 2 and "output_format" in json.loads(out)["error"]["message"]
    code, out, _ = run_cli(capsys, "rank", str(docs), "--rubric", "x", "--judge", "mock", "--examples",
                           str(tmp_path / "none.jsonl"), "--json")
    assert code == 2 and json.loads(out)["error"]["code"] == "invalid_file"


def test_run_sends_context_examples_and_system(api, docs, capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    ex = tmp_path / "past.jsonl"
    ex.write_text(json.dumps({"a": "A text", "b": "B text", "winner": "B"}) + "\n")
    system = tmp_path / "s.md"
    system.write_text("Judge as an editor.\n{rules}\n{output_format}")
    code, out, _ = run_cli(capsys, "run", str(docs), "--rubric", "x", "--judge", "mock", "--context", "For nurses.",
                           "--examples", str(ex), "--system", str(system), "--dry-run", "--json")
    assert code == 0, out
    body = json.loads(next(r for r in reversed(api.requests) if r.url.path == "/v1/runs/estimate").content)
    assert body["ranking"]["context"] == "For nurses."
    assert body["ranking"]["examples"] == [{"a": "A text", "b": "B text", "winner": "B"}]
    assert body["ranking"]["system"].startswith("Judge as an editor.")
    code, out, _ = run_cli(capsys, "run", str(docs), "--rubric", "x", "--max-calls", "5", "--json")
    err = json.loads(out)["error"]
    assert code == 2 and err["code"] == "unsupported" and "--max-cost" in err["hint"]


def test_max_calls_caps_an_unpriced_run(docs, capsys, tmp_path):
    many = tmp_path / "many"
    many.mkdir()
    for i in range(10):
        (many / ("d%d.md" % i)).write_text("doc %d [[q=0.%d]]" % (i, i))
    code, out, err = run_cli(capsys, "rank", str(many), "--rubric", "x", "--judge", "mock", "--max-calls", "7", "--json")
    doc = json.loads(out)
    assert code == 0 and doc["estimate"]["calls"]["max"] == 7
    assert doc["run"]["calls"]["done"] + doc["run"]["calls"]["failed"] == 7
    assert "Stopped by the call cap: 7 of 7 calls" in doc["run"]["status_message"] and doc["run"]["stopped_by"] == "call_cap"
    _, _, err = run_cli(capsys, "rank", str(many), "--rubric", "x", "--judge", "mock", "--max-calls", "7", "--dry-run")
    assert "7 judge calls (at most, --max-calls)" in err


def test_detach_then_watch_and_cancel(api, docs, capsys, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    code, out, _ = run_cli(capsys, "run", str(docs), "--rubric", "Better?", "--judge", "mock", "--detach")
    run_id = out.strip()
    assert code == 0 and run_id in api.runs
    code, out, _ = run_cli(capsys, "runs", "watch", run_id, "--json")
    assert code == 0 and json.loads(out)["run"]["status"] == "done"
    _, out, _ = run_cli(capsys, "run", str(docs), "--rubric", "x", "--judge", "mock", "--detach")
    other = out.strip()
    assert run_cli(capsys, "runs", "cancel", other)[0] == 0
    code, out, _ = run_cli(capsys, "runs", "watch", other, "--json")
    assert code == 1 and json.loads(out)["run"]["status"] == "canceled"


def test_list_show_and_not_found(api, docs, capsys, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    code, out, _ = run_cli(capsys, "datasets", "push", str(docs))
    ds_id = out.strip()
    assert code == 0 and ds_id in api.datasets
    code, out, _ = run_cli(capsys, "datasets", "list")
    assert code == 0 and ds_id in out
    code, out, _ = run_cli(capsys, "datasets", "get", ds_id, "--json")
    assert json.loads(out)["n_items"] == 3
    code, out, _ = run_cli(capsys, "datasets", "get", "00000000-0000-0000-0000-000000000000", "--json")
    assert code == 4 and json.loads(out)["error"]["code"] == "dataset_not_found"
    assert run_cli(capsys, "runs", "list", "--json")[0] == 0
    code, _, err = run_cli(capsys, "run", "not-a-folder", "--rubric", "x")
    assert code == 2 and "neither a folder" in err and "nor a dataset id" in err


def test_rank_needs_two_documents(tmp_path, capsys):
    (tmp_path / "only.md").write_text("one")
    code, out, _ = run_cli(capsys, "rank", str(tmp_path), "--rubric", "x", "--judge", "mock", "--json")
    assert code == 2 and json.loads(out)["error"]["code"] == "too_few_items"


def test_rubric_from_file(tmp_path, docs, capsys):
    (tmp_path / "rubric.md").write_text("Prefer the clearest.\n")
    code, out, _ = run_cli(capsys, "rank", str(docs), "--rubric", str(tmp_path / "rubric.md"),
                           "--judge", "mock", "--rounds", "1", "--json")
    assert code == 0 and json.loads(out)["run"]["ranking"]["rubric"] == "Prefer the clearest."


def test_every_command_takes_json():
    from supposing.cli import build_parser

    parser = build_parser()
    seen = []

    def walk(p, path):
        subs = [a for a in p._actions if a.__class__.__name__ == "_SubParsersAction"]
        if not subs:
            seen.append(path)
            assert any("--json" in a.option_strings for a in p._actions), path
        for s in subs:
            for name, child in s.choices.items():
                walk(child, [*path, name])

    walk(parser, [])
    assert len(seen) >= 15


def test_mcp_without_the_extra_says_how_to_install(capsys, monkeypatch):
    import sys

    monkeypatch.setattr("supposing.cli.MCP_MIN_PYTHON", (3, 0))
    monkeypatch.setitem(sys.modules, "supposing.mcp_server", None)  # importing it now raises ImportError
    code, out, _ = run_cli(capsys, "mcp", "--json")
    err = json.loads(out)["error"]
    assert code == 2 and err["code"] == "mcp_not_installed" and "supposing[mcp]" in err["hint"]


def test_mcp_passes_mode_and_args(capsys, monkeypatch):
    import sys
    import types

    seen = []
    fake = types.ModuleType("supposing.mcp_server")
    fake.main = lambda argv: seen.append(argv) or 0  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "supposing.mcp_server", fake)
    monkeypatch.setattr("supposing.cli.MCP_MIN_PYTHON", (3, 0))
    assert run_cli(capsys, "mcp", "--local")[0] == 0
    assert seen == [["--local"]]


def test_mcp_on_a_python_too_old_for_the_sdk_says_what_to_run(capsys, monkeypatch):
    monkeypatch.setattr("supposing.cli.MCP_MIN_PYTHON", (99, 0))
    code, _, err = run_cli(capsys, "mcp")
    assert code == 2
    assert err.strip().splitlines() == [err.strip()]  # one line
    assert "Python 99.0 or later" in err and "uvx --python 3.12 'supposing[mcp]' mcp" in err


def test_criteria_is_not_a_flag(tmp_path):
    with pytest.raises(SystemExit) as e:
        main(["rank", str(tmp_path), "--criteria", "x"])
    assert e.value.code == 2


def test_retrying_a_run_reuses_the_upload(api, docs, capsys, monkeypatch):
    """An agent that gets exit 7 and retries with --yes must not leave a second copy of the folder behind."""
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    assert run_cli(capsys, "run", str(docs), "--rubric", "x", "--judge", "mock", "--detach")[0] == 0
    code, _, err = run_cli(capsys, "run", str(docs), "--rubric", "x", "--judge", "mock", "--detach")
    assert code == 0 and "uploaded before" in err and len(api.datasets) == 1
    (docs / "doc0.md").write_text("Changed text")  # different files: a new dataset
    run_cli(capsys, "run", str(docs), "--rubric", "x", "--judge", "mock", "--detach")
    assert len(api.datasets) == 2


def test_unavailable_provider_is_refused_before_uploading(api, docs, capsys, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    api.providers = ["mock"]  # a workspace without an OpenRouter key
    for flags in (["--judge", "quick"], []):  # no --judge means quick, on OpenRouter
        code, out, _ = run_cli(capsys, "run", str(docs), "--rubric", "x", *flags, "--json")
        err = json.loads(out)["error"]
        assert code == 5 and err["code"] == "provider_unavailable" and "mock" not in err["hint"]
        assert "credit" in err["hint"].lower()
    assert not api.datasets


def test_dry_run_prices_a_run_the_workspace_cannot_pay_for_yet(api, docs, capsys, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    api.providers = []  # hosted before payments open: nothing can pay
    api.billing_enabled = False
    code, out, _ = run_cli(capsys, "run", str(docs), "--rubric", "x", "--dry-run", "--json")
    doc = json.loads(out)
    assert code == 0 and doc["estimate"]["calls"]["max"] and doc["can_start"] is False
    assert doc["blocked_by"]["code"] == "provider_unavailable"
    assert "OpenRouter key" in doc["blocked_by"]["hint"] and "mock" not in doc["blocked_by"]["hint"]
    code, _, err = run_cli(capsys, "run", str(docs), "--rubric", "x", "--dry-run")
    assert code == 0 and "Estimate:" in err and "Can't start yet" in err


def test_rank_without_a_key_fails_before_asking_to_spend(docs, capsys, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    code, out, _ = run_cli(capsys, "rank", str(docs), "--rubric", "x", "--json")
    err = json.loads(out)["error"]
    assert code == 2 and err["code"] == "provider_unavailable" and "OPENROUTER_API_KEY" in err["hint"]


def test_usage_errors_are_json_with_json(capsys):
    code, out, err = run_cli(capsys, "run", "./x", "--judge", "mock", "--json")
    body = json.loads(out)["error"]
    assert code == 2 and body["code"] == "usage" and "--rubric" in body["message"] and err == ""
    with pytest.raises(SystemExit):
        main(["run", "./x"])  # without --json, argparse's usage text as usual
    assert "required" in capsys.readouterr().err


def test_rank_prints_the_engines_judge_line(docs, capsys):
    code, out, _ = run_cli(capsys, "rank", str(docs), "--rubric", "x", "--judge", "mock", "--rounds", "2",
                           "--json")
    line = json.loads(out)["results"]["ranking"]["diagnostics"]["reliability"]["line"]
    _, text, _ = run_cli(capsys, "rank", str(docs), "--rubric", "x", "--judge", "mock", "--rounds", "2")
    assert code == 0 and line in text  # once: in the summary or on its own "Judge:" line
    assert text.count(line) == 1


def test_json_reports_skipped_files(api, docs, capsys, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    (docs / "photo.png").write_bytes(b"\x89PNG")
    flags = ["--rubric", "x", "--judge", "mock", "--rounds", "1", "--json"]
    for cmd in (["rank", str(docs)], ["run", str(docs)], ["run", str(docs), "--dry-run"]):
        code, out, err = run_cli(capsys, *cmd, *flags)
        assert code == 0 and [s["path"] for s in json.loads(out)["skipped"]] == ["photo.png"]
        assert err == ""


def test_rubric_file_text_goes_to_the_judge_without_its_heading(api, docs, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    (tmp_path / "grant.md").write_text("# Grants\n\nWhich proposal is most fundable? Weigh impact twice as much "
                                       "as feasibility.\n")
    for cmd in ("rank", "run"):
        code, out, _ = run_cli(capsys, cmd, str(docs), "--rubric", str(tmp_path / "grant.md"),
                               "--judge", "mock", "--rounds", "1", "--json")
        rubric = json.loads(out)["run"]["ranking"]["rubric"]
        assert code == 0 and rubric.startswith("Which proposal is most fundable?"), rubric
    sent = json.loads(next(r for r in api.requests if r.url.path == "/v1/runs").content)
    assert sent["ranking"]["rubric"].endswith("twice as much as feasibility.")


def test_login_without_a_terminal_or_key_says_how(api, capsys):
    code, out, _ = run_cli(capsys, "login", "--json")  # stdin is empty and not a terminal (fixture)
    err = json.loads(out)["error"]
    assert code == 3 and err["code"] == "no_api_key" and "--api-key" in err["hint"]


@pytest.mark.parametrize("key", ["sp_xxxxxxx\u2026", "sp_abc def", "sk-or-v1-abc"])
def test_a_key_that_cannot_be_whole_is_an_error_object_not_a_traceback(api, capsys, monkeypatch, tmp_path, key):
    """A key copied with the page's ellipsis used to end in UnicodeEncodeError from httpx (sp-m1d.60)."""
    for name in ("a", "b"):
        (tmp_path / ("%s.md" % name)).write_text("# %s\ntext" % name)
    monkeypatch.setenv("SUPPOSING_API_KEY", key)
    code, out, _ = run_cli(capsys, "run", str(tmp_path), "--rubric", "Better?", "--judge", "quick", "--json")
    err = json.loads(out)["error"]
    assert code == 3 and err["code"] == "invalid_api_key" and "SUPPOSING_API_KEY" in err["message"]
    assert "Paste the whole key" in err["hint"] and not api.requests
    code, out, _ = run_cli(capsys, "login", "--api-key", key, "--json")
    assert code == 3 and json.loads(out)["error"]["code"] == "invalid_api_key"


def test_missing_rubric_file_says_what_to_do(tmp_path, capsys):
    code, out, _ = run_cli(capsys, "rank", str(tmp_path), "--rubric", "nope.md", "--json")
    msg = json.loads(out)["error"]["message"]
    assert code == 2 and "nope.md" in msg and "Create it" in msg and "in quotes" in msg


def test_billing_commands(api, capsys, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    code, out, _ = run_cli(capsys, "billing", "--json")
    assert code == 0 and json.loads(out)["balance_usd"] == 2.0
    code, out, _ = run_cli(capsys, "billing")
    assert code == 0 and "Balance $2.00" in out and "supposing billing topup <10|25|50>" in out
    assert "Plan: Pay as you go" in out and "datasets            4 of 20" in out
    assert "rankings this month 3 of 50" in out and "https://app.test/billing?upgrade=1" in out
    code, out, err = run_cli(capsys, "billing", "subscribe")  # back at $20 a month (sp-2mt.29)
    assert code == 0 and out.strip() == "https://checkout.test/cs_sub" and "Subscription" in err
    code, out, _ = run_cli(capsys, "billing", "ledger", "--json")
    assert code == 0 and json.loads(out)["data"][0]["kind"] == "grant"
    code, out, err = run_cli(capsys, "billing", "topup", "10")
    assert code == 0 and out.strip() == "https://checkout.test/cs_test_1" and "$10.00" in err
    sent = json.loads(next(r for r in api.requests if r.url.path == "/v1/billing/checkout").content)
    assert sent == {"amount_usd": 10}
    code, out, _ = run_cli(capsys, "billing", "topup", "ten", "--json")
    assert code == 2 and "whole US dollars" in json.loads(out)["error"]["message"]
    code, out, _ = run_cli(capsys, "billing", "portal")
    assert code == 0 and out.strip() == "https://app.test/billing"  # the web page: the portal needs a person
    assert not [r for r in api.requests if r.url.path == "/v1/billing/portal"]
    code, out, _ = run_cli(capsys, "usage")
    assert code == 0 and "3 runs" in out and "Credit balance $2.00" in out
    code, out, _ = run_cli(capsys, "whoami")
    assert code == 0 and "Credit balance $2.00" in out


def test_plan_lines_say_how_to_fix_a_failed_payment():
    """Stripe sends no failed-payment email (lead, 2026-12-08): the CLI says it, in the grace and after it."""
    from supposing.cli.billing import plan_lines

    base = {"plan_name": "Subscription", "plan": "subscription", "limits": {}, "upgrade_url": None}
    failing = {"status": "past_due", "grace_until": "2027-01-01T00:00:00Z", "cancel_at_period_end": False}
    assert "update the card by 2027-01-01: supposing billing portal" in plan_lines({**base, "subscription": failing})[0]
    lapsed = plan_lines({**base, "plan": "free", "plan_name": "Pay as you go", "subscription": failing,
                         "upgrade_url": "https://app.test/billing?upgrade=1"})
    assert "payment failed; update the card: supposing billing portal" in lapsed[0]
    assert not any("subscribe" in line for line in lapsed)  # the card is the way back, not a second Subscription


def test_pricing_needs_no_key(api, capsys):
    code, out, _ = run_cli(capsys, "pricing")
    assert code == 0 and "economy" in out and "mistralai/mistral-nemo" in out and "Usage fee" not in out
    code, out, _ = run_cli(capsys, "pricing", "--json")
    assert json.loads(out)["models"][0]["usd_per_mtok_input"] == 0.0377


def test_pricing_and_models_under_catalogue_pricing(api, capsys, monkeypatch):
    api.pricing = {"free_grant_usd": 0, "min_topup_usd": 3, "max_topup_usd": 1000, "pricing": "catalogue",
                   "models": [{"id": "mistralai/mistral-nemo", "name": "Mistral Nemo", "level": "economy",
                               "vendor": "Mistral", "open_weights": True, "default": True,
                               "usd_per_mtok_input": 0.0377, "usd_per_mtok_output": 0.039, "example_usd": 0.0102},
                              {"id": "anthropic/claude-haiku-5.5", "name": "Claude Haiku 5.5", "level": "quick",
                               "vendor": "Anthropic", "open_weights": False, "default": True,
                               "usd_per_mtok_input": 0.13, "usd_per_mtok_output": 0.65, "example_usd": 0.0669}],
                   "example": {"model": "anthropic/claude-haiku-5.5", "items": 40, "rounds": 8, "calls": 160,
                               "words_per_item": 500, "expected_usd": 0.0669, "max_usd": 0.19}}
    code, out, _ = run_cli(capsys, "pricing")
    assert code == 0 and "mistralai/mistral-nemo" in out and "$0.0377" in out and "$0.65" in out
    assert "open weights" in out and "Pass the level as --judge" in out and "$1 buys $1 of credit" in out
    assert "on quick (anthropic/claude-haiku-5.5): about $0.07, at most $0.19" in out and "Usage fee" not in out
    assert "Subscription" not in out and "supposing rank" in out
    option = {"id": "mistralai/mistral-nemo", "name": "Mistral Nemo", "level": "economy", "recommended": True,
              "open_weights": True, "prices": {"usd_per_mtok_input": 0.0377, "usd_per_mtok_output": 0.039, "fixed": True},
              "cost_usd": {"per_call": 0.00005, "expected": None, "max": None, "min": None}, "available": True}
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    api.models_body = {"data": [{**option, "kind": "catalogue", "default": False}], "next_cursor": None}
    code, out, _ = run_cli(capsys, "models")
    assert code == 0 and "economy" in out and "$0.0377 / $0.039" in out and "open weights" in out
    assert "Subscription" not in out and "supposing rank" in out


def test_billed_estimate_shows_price_and_balance_after(api, docs, capsys, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    code, _, err = run_cli(capsys, "run", str(docs), "--rubric", "x", "--dry-run")
    assert code == 0, err
    assert "at most $0.05 held from credit" in err and "balance $2.00, $1.95 after at most" in err


def test_not_enough_credit_stops_before_spending(api, docs, capsys, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    api.balance = 0.01
    code, out, _ = run_cli(capsys, "run", str(docs), "--rubric", "x", "--yes", "--json")
    err = json.loads(out)["error"]
    assert code == 8 and err["code"] == "insufficient_credit"
    assert err["topup_url"] == "https://app.test/billing" and err["topup_command"] == "supposing billing topup 10"
    assert not api.runs
    code, _, stderr = run_cli(capsys, "run", str(docs), "--rubric", "x", "--yes")
    assert code == 8 and "short by $0.04" in stderr and "supposing billing topup 10" in stderr


def test_dry_run_says_it_cannot_start_without_credit(api, docs, capsys, monkeypatch):
    """can_start was true at zero credit and the real start then exited 8 (sp-m1d.75)."""
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    api.balance = 0.01
    code, out, _ = run_cli(capsys, "run", str(docs), "--rubric", "x", "--dry-run", "--json")
    doc = json.loads(out)
    assert code == 0 and doc["can_start"] is False
    assert doc["blocked_by"]["code"] == "insufficient_credit" and "short by $0.04" in doc["blocked_by"]["message"]
    assert doc["blocked_by"]["topup_command"] == "supposing billing topup 10" and not api.runs
    code, _, err = run_cli(capsys, "run", str(docs), "--rubric", "x", "--dry-run")
    assert code == 0 and "Can't start yet" in err and "supposing billing topup 10" in err and "Start it" not in err
    api.balance = 2.0
    code, out, _ = run_cli(capsys, "run", str(docs), "--rubric", "x", "--dry-run", "--json")
    assert json.loads(out)["can_start"] is True and json.loads(out)["blocked_by"] is None


def test_api_402_is_shown_with_where_to_top_up(api, docs, capsys, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    api.refuse_runs_for_credit = True  # the server's hold refuses it even though the estimate looked affordable
    code, out, _ = run_cli(capsys, "run", str(docs), "--rubric", "x", "--yes", "--json")
    err = json.loads(out)["error"]
    assert code == 8 and err["code"] == "insufficient_credit" and "https://app.test/billing" in err["hint"]
    assert err["topup_command"] == "supposing billing topup 10" and err["balance_usd"] == 2.0
    code, _, stderr = run_cli(capsys, "run", str(docs), "--rubric", "x", "--yes")
    assert code == 8 and "Add credit now: supposing billing topup 10" in stderr
    assert stderr.count("https://app.test/billing") == 1  # the hint names it; no repeat


@pytest.fixture
def outputs_jsonl(tmp_path):
    p = tmp_path / "outputs.jsonl"
    rows = [{"id": "out-%02d" % i, "model": "m%d" % (i % 2), "prompt": "Explain tides.",
             "output": "Answer %d [[q=0.%02d]]" % (i, 10 + 9 * i)} for i in range(1, 6)]
    rows.append({"id": "out-06", "model": "m0", "prompt": "Explain tides.", "output": ""})  # no text: skipped
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and capsys.readouterr().out.startswith("supposing ")


def test_rank_a_jsonl_keeps_source_ids(outputs_jsonl, capsys):
    code, out, err = run_cli(capsys, "rank", str(outputs_jsonl), "--rubric", "Clearest?", "--judge", "mock",
                             "--rounds", "2", "--json")
    assert code == 0, err
    doc = json.loads(out)
    board = doc["results"]["ranking"]["leaderboard"]
    assert {e["item_id"] for e in board} == {"out-01", "out-02", "out-03", "out-04", "out-05"}
    assert all(e["title"] == e["item_id"] for e in board)
    assert doc["skipped"] == [{"path": "outputs.jsonl#out-06", "reason": "no text in output"}]


def test_text_fields_join_and_title_and_metadata(tmp_path, capsys, api, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    csv_path = tmp_path / "applications.csv"
    csv_path.write_text("Submission ID,Project title,Summary,Plan,Email\n"
                        "A1,Clean wells,Ten wells for 5000 people.,Drill in spring.,a@x.org\n"
                        "A2,Reading club,Weekly club for 40 children.,Start in May.,b@x.org\n")
    flags = ["--text-field", "Summary", "--text-field", "Plan", "--id-field", "Submission ID",
             "--title-field", "Project title", "--metadata-field", "Email"]
    code, out, err = run_cli(capsys, "datasets", "push", str(csv_path), *flags, "--json")
    assert code == 0, out + err
    assert api.commits[-1]["mapping"] == {"id_field": "Submission ID", "title_field": "Project title",
                                          "text_fields": ["Summary", "Plan"], "metadata_fields": ["Email"]}
    ds = api.datasets[json.loads(out)["id"]]
    first = ds["items"][0]
    assert first["title"] == "Clean wells" and first["source_id"] == "A1"
    assert first["text"] == "## Summary\n\nTen wells for 5000 people.\n\n## Plan\n\nDrill in spring."
    code, out, _ = run_cli(capsys, "rank", str(csv_path), "--rubric", "x", "--judge", "mock", "--rounds", "1",
                           *flags, "--json")
    assert code == 0 and {e["item_id"] for e in json.loads(out)["results"]["ranking"]["leaderboard"]} == {"A1", "A2"}


def test_bad_fields_say_which_exist(outputs_jsonl, tmp_path, capsys):
    code, out, _ = run_cli(capsys, "rank", str(outputs_jsonl), "--rubric", "x", "--judge", "mock",
                           "--text-field", "answer", "--json")
    err = json.loads(out)["error"]
    assert code == 2 and err["code"] == "invalid_file" and "id, model, prompt, output" in err["message"]
    plain = tmp_path / "plain.jsonl"
    plain.write_text('{"id": "1", "body_md": "a"}\n{"id": "2", "body_md": "b"}\n')
    code, out, _ = run_cli(capsys, "rank", str(plain), "--rubric", "x", "--judge", "mock", "--json")
    err = json.loads(out)["error"]
    assert code == 2 and "Which field" in err["message"] and "--text-field" in err["hint"]
    dup = tmp_path / "dup.jsonl"
    dup.write_text('{"id": "1", "text": "a"}\n{"id": "1", "text": "b"}\n')
    code, out, _ = run_cli(capsys, "rank", str(dup), "--rubric", "x", "--judge", "mock", "--json")
    assert code == 2 and "repeats the id" in json.loads(out)["error"]["message"]


def test_field_flags_on_a_folder_are_refused(docs, capsys):
    code, out, _ = run_cli(capsys, "rank", str(docs), "--rubric", "x", "--judge", "mock", "--text-field", "x",
                           "--json")
    assert code == 2 and json.loads(out)["error"]["code"] == "usage"


def test_spreadsheet_without_flags_uses_the_servers_guess(api, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    csv_path = tmp_path / "apps.csv"
    csv_path.write_text("ID,Email,Answer\nA1,a@x.org,First answer\nA2,b@x.org,Second answer\nA3,c@x.org,\n")
    code, out, err = run_cli(capsys, "datasets", "push", str(csv_path), "--json")
    assert code == 0, err
    doc = json.loads(out)
    assert api.commits[-1]["mapping"]["text_fields"] == ["Answer"] and doc["n_items"] == 2
    assert doc["skipped"] == [{"path": "apps.csv#row 3", "reason": "no text"}]
    code, out, _ = run_cli(capsys, "datasets", "push", str(csv_path), "--id-field", "ID", "--json")
    assert api.commits[-1]["mapping"]["id_field"] == "ID" and api.commits[-1]["mapping"]["title_field"] is None


def test_run_reuses_an_identical_csv_import(api, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    csv_path = tmp_path / "apps.csv"
    csv_path.write_text("ID,Answer\nA1,First answer\nA2,Second answer\n")
    flags = ["--rubric", "x", "--judge", "mock", "--text-field", "Answer", "--id-field", "ID", "--detach"]
    assert run_cli(capsys, "run", str(csv_path), *flags)[0] == 0
    code, _, err = run_cli(capsys, "run", str(csv_path), *flags)
    assert code == 0 and "uploaded before" in err and len(api.commits) == 1


def test_folder_with_pdfs_is_uploaded_with_redaction_and_duplicates_shown(api, docs, capsys, monkeypatch):
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    (docs / "scan.pdf").write_bytes(b"%PDF-1.4 fake")
    code, out, err = run_cli(capsys, "datasets", "push", str(docs), "--redact")
    assert code == 0, err
    body = api.uploads[-1]
    assert b'filename="scan.pdf"' in body and b'filename="doc0.md"' in body and b'name="redact"' in body
    assert "Likely duplicates" not in err  # every text differs
    (docs / "copy.md").write_text((docs / "doc0.md").read_text())
    code, _, err = run_cli(capsys, "datasets", "push", str(docs))
    assert code == 0 and "Likely duplicates (identical, 100% alike): copy.md, doc0.md" in err


def test_xlsx_is_for_the_cloud(tmp_path, capsys):
    book = tmp_path / "apps.xlsx"
    book.write_bytes(b"PK")
    code, out, _ = run_cli(capsys, "rank", str(book), "--rubric", "x", "--judge", "mock", "--json")
    err = json.loads(out)["error"]
    assert code == 2 and err["code"] == "invalid_file" and "supposing run apps.xlsx" in err["hint"]


def test_results_show_your_id_when_the_title_differs():
    from supposing.cli.output import _item_label

    assert _item_label({"item_id": "u", "title": "Clean wells", "source_id": "A1"}) == "Clean wells [A1]"
    assert _item_label({"item_id": "u", "title": "A1", "source_id": "A1"}) == "A1"


def test_samples_and_rank_a_sample(capsys):
    code, out, _ = run_cli(capsys, "samples", "--json")
    ids = [s["id"] for s in json.loads(out)["data"]]
    assert code == 0 and "stories" in ids
    code, out, err = run_cli(capsys, "rank", "--sample", "stories", "--judge", "mock", "--rounds", "1", "--json")
    assert code == 0, err
    doc = json.loads(out)
    from supposing import samples

    assert doc["run"]["ranking"]["rubric"] == samples.load("stories")["rubric"]
    assert len(doc["results"]["ranking"]["leaderboard"]) == samples.list_samples()[0]["n_items"]
    code, out, _ = run_cli(capsys, "rank", "--sample", "nope", "--judge", "mock", "--json")
    assert code == 4 and json.loads(out)["error"]["code"] == "sample_not_found"
    code, out, _ = run_cli(capsys, "rank", "--judge", "mock", "--json")
    assert code == 2 and "--sample" in json.loads(out)["error"]["hint"]


def test_run_max_chars_none_reads_every_document_in_full(api, docs, capsys, monkeypatch):
    """`run --max-chars none` sent no limit, so the API cut at 60,000 anyway; it now asks for the longest document's
    length (the estimate's full_max_chars), and the estimate line names it (sp-m1d.79)."""
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    api.long_items = {"max_chars": 60000, "count": 1, "longest_id": None, "longest_chars": 80003, "model_max_chars": None,
                      "count_over_model": 0, "fits_model": True, "full_max_chars": 80003, "full_cost_usd": {"max": 0.0042, "expected": None,
                                                                                    "min": None, "per_call": None}}
    code, _, err = run_cli(capsys, "run", str(docs), "--rubric", "x", "--dry-run")
    assert code == 0 and "1 of 3 items are longer than 60,000 characters" in err
    assert "max_chars 80003 reads them in full (at most $0.0042)" in err and err.count("longer than") == 1
    code, _, _ = run_cli(capsys, "run", str(docs), "--rubric", "x", "--max-chars", "none", "--dry-run", "--json")
    sent = [json.loads(r.content) for r in api.requests if r.url.path == "/v1/runs/estimate"][-1]
    assert code == 0 and sent["ranking"]["max_chars"] == 80003
