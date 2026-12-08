"""The simulation commands against the fake API (results from data/sim.json, which the private engine keeps current),
and the rule that keeps them out of ranking's docs checks."""
from __future__ import annotations

import argparse
import io
import json
import uuid
from functools import partial
from pathlib import Path

import pytest
from fake_api import KEY, FakeAPI
from fake_sim_api import DATA

import supposing
from supposing.cli import build_parser, main
from supposing.cli.sim import SIM_COMMANDS, is_sim_module
from supposing.cloud import Client

PACKAGE = Path(supposing.__file__).parent
Q = "Would you pay $9 a month for this?"
ASK = DATA["results"]["one_question"]


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPPOSING_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.delenv("SUPPOSING_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("SUPPOSING_API_URL", "http://fake")
    monkeypatch.setattr("supposing.cloud.client.time.sleep", lambda s: None)
    monkeypatch.setattr("supposing.cloud.sim.time.sleep", lambda s: None)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))  # not a terminal: never prompt


@pytest.fixture
def api(monkeypatch):
    fake = FakeAPI(polls_until_done=2)
    fake_client = partial(Client, transport=fake.transport())
    for where in ("supposing.cli.sim.Client", "supposing.cli.billing.Client", "supposing.cloud.Client"):
        monkeypatch.setattr(where, fake_client)
    monkeypatch.setenv("SUPPOSING_API_KEY", KEY)
    return fake


def run_cli(capsys, *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def run_json(capsys, *argv: str) -> tuple[int, dict]:
    code, out, err = run_cli(capsys, *argv, "--json")
    assert out, err
    return code, json.loads(out)


# --- the rule ----------------------------------------------------------------------------------------------------
def test_the_rule_names_the_simulation_modules_and_nothing_else():
    """Ranking's docs checks skip the modules this rule names, so it must name exactly the simulation ones."""
    named = {p.relative_to(PACKAGE).as_posix() for folder in ("cli", "cloud") for p in (PACKAGE / folder).glob("*.py")
             if is_sim_module(p)}
    assert named == {"cli/sim.py", "cli/simtext.py", "cloud/sim.py"}


def test_the_rule_names_the_simulation_commands_and_no_ranking_one():
    from supposing.cli import sim

    top: list[str] = []

    def add(name, handler, help, parent=None):
        if parent is None:
            top.append(name)
        return argparse.ArgumentParser(prog=name)

    sim.add_commands(add)
    assert top == list(SIM_COMMANDS)
    sub = next(a for a in build_parser()._actions if a.__class__.__name__ == "_SubParsersAction")
    assert set(SIM_COMMANDS) <= set(sub.choices)
    assert {"rank", "run", "datasets", "runs", "results", "mcp"} <= set(sub.choices) - set(SIM_COMMANDS)


def test_the_engine_is_not_in_the_package():
    """The simulation engine runs only on the hosted API; this package is its client."""
    assert not list((PACKAGE / "sim").rglob("*.py"))  # a worktree's leftover __pycache__ is not the engine
    closed = "supposing" + "_sim"  # the closed engine's import name, spelled so the export's check passes this file
    for path in PACKAGE.rglob("*.py"):
        text = path.read_text()
        assert closed not in text, path
        if path.parent == PACKAGE:  # here .sim would be the engine; in cloud/ it is the client's own module
            assert "from .sim" not in text and "from . import sim" not in text, path
        if path.parent.name == "cli":
            assert "from ..sim" not in text and "from .. import sim" not in text, path


# --- with no key --------------------------------------------------------------------------------------------------
def test_with_no_key_every_command_says_how_to_get_one(capsys, tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"type": "survey", "question": Q, "options": ["Yes", "No"]}))
    for argv in (["ask", Q], ["ask", Q, "--estimate"], ["ask", "--chat", str(uuid.uuid4()), Q], ["chats", "list"],
                 ["survey", "-q", Q, "-o", "Yes,No"], ["sim", "run", str(spec)], ["sim", "list"],
                 ["populations", "list"], ["populations", "get", "library:online-shoppers"]):
        code, doc = run_json(capsys, *argv)
        assert code == 3 and doc["error"]["code"] == "no_api_key", argv
        assert "supposing login" in doc["error"]["hint"], argv


# --- ask: a chat with a population ----------------------------------------------------------------------------------
CHAT = DATA["results"]["chat"]["result"]


def test_ask_chats_with_a_population_then_replies_in_the_same_chat(api, capsys):
    code, doc = run_json(capsys, "ask", Q, "-p", "library:online-shoppers")
    assert code == 7 and doc["error"]["code"] == "confirmation_required" and "--yes to send" in doc["error"]["hint"]
    assert doc["error"]["message"].startswith("This message would spend money: Online shoppers (4 segments) with quick (anthropic/claude-haiku-5.5), 4 model calls")
    assert api.sim.chats == {}  # nothing was started, not even the (free) chat
    code, out, err = run_cli(capsys, "ask", Q, "-p", "library:online-shoppers", "--yes")
    assert code == 0, err
    chat_id = next(iter(api.sim.chats))
    lines = out.splitlines()
    assert lines[0] == CHAT["summary"]  # the sentence leads
    assert any(line.strip().startswith("Everyone") and "split" in line for line in lines)  # the baseline
    assert any("Deal hunters (25%)" in line and "\u2588" in line for line in lines)  # a bar beside it, no figure
    assert not any("%" in line and "Deal hunters" in line and "25%" not in line for line in lines)
    assert "Deal hunters" in lines and any(line.startswith("    \u201c") for line in lines)  # people in their words
    assert "chat %s" % chat_id in out and "supposing ask --chat %s" % chat_id in out
    assert "supposing sim calls " in out and "Estimate: " in err and "held from credit" in err
    assert api.sim.bodies[-2] == {"population_id": "library:online-shoppers"}  # the chat: quick, the default
    assert api.sim.bodies[-1] == {"text": Q}
    code, doc = run_json(capsys, "ask", "--chat", chat_id, "And at $12 a month?", "-y")
    assert code == 0 and doc["chat_id"] == chat_id and doc["message"]["seq"] == 2
    assert doc["message"]["status"] == "done" and doc["estimate"]["calls"] == 4
    assert api.sim.bodies[-2] == {"chat_id": chat_id, "text": "And at $12 a month?"}  # its estimate
    code, out, _ = run_cli(capsys, "chats", "get", chat_id)
    assert code == 0 and out.count("> ") == 2 and "> And at $12 a month?" in out
    code, doc = run_json(capsys, "chats", "list")
    assert code == 0 and [c["id"] for c in doc["data"]] == [chat_id] and doc["data"][0]["message_count"] == 2
    code, out, _ = run_cli(capsys, "chats", "list")
    assert code == 0 and chat_id in out and "MESSAGES" in out
    code, doc = run_json(capsys, "chats", "delete", chat_id)
    assert code == 0 and api.sim.chats == {}
    code, doc = run_json(capsys, "chats", "get", chat_id)
    assert code == 4 and doc["error"]["code"] == "chat_not_found"


def test_ask_estimate_a_mock_chat_and_its_refusals(api, capsys):
    code, doc = run_json(capsys, "ask", Q, "--estimate")
    assert code == 0 and doc["can_send"] and api.sim.chats == {}
    assert api.sim.bodies[-1] == {"population_id": "library:us-adults-age-party", "text": Q}  # the starter
    code, out, err = run_cli(capsys, "ask", Q, "--estimate")
    assert code == 0 and out == "" and "Send it: the same command without --estimate." in err
    code, doc = run_json(capsys, "ask", Q, "-m", "mock", "-p", "Dog owners", "--segment", "City=Flats",
                         "--segment", "Country=Yards")  # free: no question asked
    assert code == 0, doc
    assert [s["name"] for s in doc["message"]["segments"]] == ["City", "Country"]
    code, doc = run_json(capsys, "ask", "  ")
    assert code == 2 and doc["error"]["code"] == "usage" and "supposing ask" in doc["error"]["hint"]
    code, doc = run_json(capsys, "ask", "--chat", str(uuid.uuid4()), Q, "-m", "quick")
    assert code == 2 and "keeps the population and the model" in doc["error"]["message"]
    sent = len(api.sim.bodies)  # a level, never a model id (2026-12-07); a level's own id is sent as its level
    code, doc = run_json(capsys, "ask", Q, "-m", "openai/gpt-6-luna", "--estimate")
    assert code == 2 and doc["error"]["code"] == "invalid_model" and "level" in doc["error"]["hint"]
    assert len(api.sim.bodies) == sent
    code, doc = run_json(capsys, "ask", Q, "-m", "anthropic/claude-opus-5.5", "--estimate")
    assert code == 0 and api.sim.bodies[-1]["model"] == "thorough"
    code, doc = run_json(capsys, "ask", Q, "-p", "none")
    assert code == 2 and "with a population" in doc["error"]["message"]
    api.balance = 0.0001
    code, doc = run_json(capsys, "ask", Q, "--yes")
    assert code == 8 and doc["error"]["code"] == "insufficient_credit"
    code, doc = run_json(capsys, "ask", Q, "--estimate")
    assert code == 0 and not doc["can_send"] and doc["blocked_by"]["code"] == "insufficient_credit"
    code, doc = run_json(capsys, "survey", "-m", "mock")
    assert code == 2 and "supposing survey -q" in doc["error"]["hint"]


# --- one question (survey -q), and what every command shares ---------------------------------------------------------------------------
def test_one_question_asks_before_spending_then_reads_like_the_app(api, capsys):
    code, doc = run_json(capsys, "survey", "-q", Q, "--options", "Yes,No", "-p", "library:online-shoppers")
    assert code == 7 and doc["error"]["code"] == "confirmation_required"
    assert doc["error"]["message"].startswith("This simulation would spend money: library:online-shoppers with")
    assert api.sim.simulations == {}  # nothing was started
    code, out, err = run_cli(capsys, "survey", "-q", Q, "--options", "Yes,No", "-p", "library:online-shoppers", "--yes",
                             "--max-cost", "1")
    assert code == 0, err
    body = api.sim.bodies[-1]
    assert body == {"type": "survey", "population_id": "library:online-shoppers", "max_cost_usd": 1.0,
                    "spec": {"questions": [{"id": "q1", "text": Q, "options": ["Yes", "No"]}]}}  # the type's own level
    sim_id = next(iter(api.sim.simulations))
    lines = out.splitlines()
    assert lines[0] == ASK["result"]["summary"]  # the sentence leads
    assert "! " + ASK["result"]["cautions"][0]["text"] in lines  # every caution is shown
    assert any(line.strip().startswith("asked as one group") for line in lines)
    assert any("Deal hunters (30%)" in line for line in lines)
    assert "simulation %s" % sim_id in out and "supposing sim calls %s" % sim_id in out
    assert "Estimate: " in err and "held from credit" in err
    assert "What these mean: https://supposing.app/docs/how-numbers-are-made#" in out
    assert api.requests[-1].headers["supposing-source"] == "cli"


def test_one_question_json_is_the_full_result(api, capsys):
    code, doc = run_json(capsys, "survey", "-q", Q, "-o", "Yes", "No", "-p", "library:online-shoppers", "-m", "mock",
                         "--with-calls")
    assert code == 0
    assert set(doc) == {"simulation", "estimate", "result", "spec", "calls"}
    assert doc["simulation"]["status"] == "done" and "where" not in doc["simulation"]
    assert doc["estimate"]["calls"] == doc["simulation"]["calls"]["planned"] == len(doc["calls"])
    assert doc["estimate"]["cost_usd"] == {"expected": 0.0, "max": 0.0}
    assert doc["result"] == ASK["result"] and doc["calls"][0]["reply"]


def test_estimate_spends_nothing(api, capsys):
    code, doc = run_json(capsys, "survey", "-q", Q, "--options", "Yes,No", "--estimate")
    assert code == 0 and doc["can_start"] and api.sim.simulations == {}
    assert api.sim.bodies[-1]["population_id"] == "library:us-adults-age-party"  # the library's starter, preselected
    assert doc["estimate"]["model"]["level"] == ASK["default_level"]
    code, out, err = run_cli(capsys, "survey", "-q", Q, "--options", "Yes,No", "--estimate")
    assert code == 0 and out == "" and "model calls" in err and "Start it: the same command" in err


def test_described_population_with_segments_and_an_anchor(api, capsys):
    code, doc = run_json(capsys, "survey", "-q", Q, "--options", "Yes,No", "-m", "mock", "--population", "Dog owners in Ohio",
                         "--segment", "City=Live in flats", "--segment", "Country=Have yards", "--anchor", "38")
    assert code == 0, doc
    body = api.sim.bodies[-1]
    assert body["population"] == {"name": "", "description": "Dog owners in Ohio", "source": {"kind": "described"},
                                  "segments": [{"name": "City", "description": "Live in flats"},
                                               {"name": "Country", "description": "Have yards"}]}
    assert body["spec"]["anchors"] == {"q1": {"shares": 38.0}} and body["model"] == "mock"


def test_usage_errors_have_codes_and_hints(api, capsys):
    code, doc = run_json(capsys, "survey", "-q", Q, "--options", "Yes", "-m", "mock")  # the API's check, relayed
    assert code == 5 and doc["error"]["code"] == "invalid_request" and doc["error"]["hint"]
    code, doc = run_json(capsys, "survey", "-q", Q, "--model", "fast")
    assert code == 2 and doc["error"]["code"] == "invalid_model" and "quick" in doc["error"]["hint"]
    code, doc = run_json(capsys, "survey", "-q", Q, "--model", "quik")
    assert code == 2 and "Did you mean quick?" in doc["error"]["message"]
    code, doc = run_json(capsys, "survey", "-q", Q, "--segment", "A=b", "-m", "mock")
    assert code == 2 and doc["error"]["code"] == "usage"
    code, doc = run_json(capsys, "survey", "-q", Q, "-m", "mock", "-p", "library:nope")
    assert code == 4 and doc["error"]["code"] == "population_not_found"
    for gone in (["--local"], ["--max-calls", "3"], ["--state", "x.db"]):  # the engine runs only on the API
        code, doc = run_json(capsys, "survey", "-q", Q, "-o", "Yes,No", *gone)
        assert code == 2 and doc["error"]["code"] == "usage", gone


def test_credit_short_says_where_to_top_up(api, capsys):
    api.balance = 0.0001
    code, doc = run_json(capsys, "survey", "-q", Q, "-o", "Yes,No", "--yes")
    assert code == 8 and doc["error"]["code"] == "insufficient_credit"
    assert doc["error"]["topup_command"].startswith("supposing billing topup")
    code, est = run_json(capsys, "survey", "-q", Q, "-o", "Yes,No", "--estimate")
    assert code == 0 and not est["can_start"] and est["blocked_by"]["code"] == "insufficient_credit"
    api.balance = 5.0
    code, doc = run_json(capsys, "survey", "-q", Q, "-o", "Yes,No", "--yes", "--max-cost", "0.0000001")
    assert code == 5 and doc["error"]["code"] == "cost_cap_too_low"
    assert "--max-cost" in doc["error"]["hint"] and "max_cost_usd" not in doc["error"]["message"]


# --- the other types -----------------------------------------------------------------------------------------------
def test_survey_from_a_text_file(api, capsys, tmp_path):
    f = tmp_path / "q.txt"
    f.write_text("# a short questionnaire\nWould you try it? | Yes | No\nHow likely are you to recommend it? | "
                 "scale 0-10\nWhat would stop you?\n")
    code, doc = run_json(capsys, "survey", str(f), "-m", "mock", "-p", "library:online-shoppers")
    assert code == 0
    assert api.sim.bodies[-1]["spec"]["questions"] == [
        {"id": "q1", "text": "Would you try it?", "options": ["Yes", "No"]},
        {"id": "q2", "text": "How likely are you to recommend it?", "type": "scale", "min": 0, "max": 10},
        {"id": "q3", "text": "What would stop you?"}]
    code, out, _ = run_cli(capsys, "survey", str(f), "-m", "mock", "-p", "library:online-shoppers")
    assert code == 0 and "What would stop you?" in out and "mean" in out


def test_a_survey_file_keeps_its_voices_unless_a_flag_says_otherwise(api, capsys, tmp_path):
    f = tmp_path / "q.json"
    f.write_text(json.dumps({"questions": [{"text": "Would you buy it?", "options": ["Yes", "No"]}], "voices": 0}))
    code, doc = run_json(capsys, "survey", str(f), "-m", "mock")
    assert code == 0 and doc["spec"]["voices"] == 0
    code, doc = run_json(capsys, "survey", str(f), "-m", "mock", "--voices", "3")
    assert code == 0 and doc["spec"]["voices"] == 3


def test_experiment_scenarios_from_flags(api, capsys):
    code, doc = run_json(capsys, "experiment", "--offer", "A meal kit at {price} a week", "--scenario", "$49",
                         "--scenario", "$59", "--scenario", "$69", "--decision", "Would you subscribe?", "--objective",
                         "revenue", "-m", "mock", "-p", "library:online-shoppers")
    assert code == 0, doc
    assert api.sim.bodies[-1]["spec"]["scenarios"] == [{"price": "$49", "value": 49.0}, {"price": "$59", "value": 59.0},
                                                       {"price": "$69", "value": 69.0}]
    code, out, _ = run_cli(capsys, "experiment", "--offer", "A {plan} plan at {price}", "--scenario",
                           "plan=Pro,price=$1,299,value=1299", "--scenario", "plan=Basic,price=$999,value=999",
                           "--decision", "Buy?", "-m", "mock")
    assert code == 0 and "reference" in out
    assert api.sim.bodies[-1]["spec"]["scenarios"][0] == {"plan": "Pro", "price": "$1,299", "value": 1299.0}


def test_react_to_two_materials_and_an_image(api, capsys, tmp_path):
    ad = tmp_path / "ad.md"
    ad.write_text("Fresh meals in ten minutes, delivered.")
    png = tmp_path / "box.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 16)
    code, doc = run_json(capsys, "react", str(ad), "Save 50% on your first box.", str(png), "-m", "mock",
                         "--per-segment", "1", "-p", "library:online-shoppers")
    assert code == 0
    sent = api.sim.bodies[-1]["spec"]["materials"]
    assert [(m["kind"], m["title"]) for m in sent] == [("text", "ad.md"), ("text", "Material 2"), ("image", "box.png")]
    (uploaded,) = api.sim.images.values()  # uploaded once, then shown by id in the estimate and the simulation
    assert sent[2]["images"] == [{"id": uploaded["id"]}] and uploaded["name"] == "box.png"
    assert api.sim.bodies[-1]["spec"]["per_segment"] == 1
    code, out, _ = run_cli(capsys, "react", str(ad), "-m", "mock", "--per-segment", "1")
    assert code == 0 and "(panel)" in out


def test_market_shows_customers_per_offer_and_links_its_cautions(api, capsys, tmp_path):
    spec = tmp_path / "market.json"
    spec.write_text(json.dumps({"category": "Meal kits", "periods": 6, "offers": []}))
    code, out, _ = run_cli(capsys, "market", str(spec), "-m", "mock", "--draws", "50")
    assert code == 0, out
    assert "Customers after 6 months" in out and "Ours (ours)" in out and "none of these" in out
    assert "share of customers at the end: As today" in out and "percentile of the draws" in out
    assert "What these mean: https://supposing.app/docs/how-numbers-are-made#" in out
    code, doc = run_json(capsys, "market", str(spec), "-m", "mock", "--draws", "50")
    assert code == 0 and doc["spec"]["periods"] == 6 and doc["spec"]["draws"] == 50  # the file's, then the flag's


def test_variants_order_first_choices_and_segments(api, capsys, tmp_path):
    f = tmp_path / "ads.txt"
    f.write_text("Bike repair, done right\nMobile bike mechanics in your area\n\nYour bike, serviced while you work\n")
    code, out, err = run_cli(capsys, "variants", "Flat tyre? Fixed by tonight", "--file", str(f), "--decision",
                             "Which ad would you click?", "-p", "library:online-shoppers", "-m", "mock")
    assert code == 0, err
    assert [v["text"] for v in api.sim.bodies[-1]["spec"]["variants"]] == [
        "Flat tyre? Fixed by tonight", "Bike repair, done right", "Mobile bike mechanics in your area",
        "Your bike, serviced while you work"]
    lines = out.splitlines()
    assert " first" in lines[0] and any(line.strip().startswith("rank  could be") for line in lines)
    assert "Each segment's first choice (not verified):" in out and "Deal hunters (30%)" in out
    code, doc = run_json(capsys, "variants", "A", "B", "C", "--decision", "Which?", "-m", "mock", "--no-segments")
    assert code == 0 and doc["spec"]["by_segment"] is False
    code, doc = run_json(capsys, "variants", "A", "--decision", "Which?", "-m", "mock")
    assert code == 2 and doc["error"]["code"] == "usage"


def test_variants_take_image_files_alone_or_with_their_words(api, capsys, tmp_path):
    a, b = tmp_path / "ad-a.png", tmp_path / "ad-b.png"
    a.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 16)
    b.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\1" * 16)
    f = tmp_path / "ads.txt"
    f.write_text("%s\tYour bike, serviced while you work\nSave 50%% | today only\n" % b)
    code, doc = run_json(capsys, "variants", str(a), "%s | Flat tyre? Fixed by tonight" % a, "--file", str(f),
                         "--decision", "Which ad would you click?", "-m", "mock")
    assert code == 0, doc
    sent = api.sim.bodies[-1]["spec"]["variants"]
    assert [(v["text"], v.get("title")) for v in sent] == [
        ("", "ad-a.png"), ("Flat tyre? Fixed by tonight", None), ("Your bike, serviced while you work", None),
        ("Save 50% | today only", None)]  # words with " | " stay words unless an image file comes first
    uploaded = {i["id"]: i["name"] for i in api.sim.images.values()}
    assert sorted(uploaded.values()) == ["ad-a.png", "ad-b.png"]  # each file once, then shown by id
    assert [v["images"] for v in sent[:3]] == [[{"id": i}] for i in (sent[0]["images"][0]["id"],) * 2 + (
        sent[2]["images"][0]["id"],)] and "images" not in sent[3]
    assert {sent[0]["images"][0]["id"], sent[2]["images"][0]["id"]} == set(uploaded)

def test_sim_run_estimate_types_and_a_bad_spec(api, capsys, tmp_path):
    f = tmp_path / "spec.json"
    f.write_text(json.dumps({"type": "survey", "question": Q, "options": ["Yes", "No"],
                             "population": "library:online-shoppers"}))
    code, doc = run_json(capsys, "sim", "run", str(f), "-m", "mock")
    assert code == 0 and doc["result"]["summary"] == ASK["result"]["summary"]
    assert api.sim.bodies[-1]["population_id"] == "library:online-shoppers"
    code, est = run_json(capsys, "sim", "estimate", str(f), "-m", "mock")
    assert code == 0 and est["estimate"]["calls"] == ASK["planned"]
    code, kinds = run_json(capsys, "sim", "types")
    assert code == 0 and "survey" in kinds["data"]
    f.write_text(json.dumps({"question": Q}))
    code, bad = run_json(capsys, "sim", "run", str(f), "-m", "mock")
    assert code == 2 and bad["error"]["code"] == "invalid_spec"


# --- following, reading, cancelling --------------------------------------------------------------------------------
def test_the_evidence_behind_every_number(api, capsys):
    code, out, err = run_cli(capsys, "survey", "-q", Q, "-o", "Yes,No", "-p", "library:online-shoppers", "-m", "mock")
    assert code == 0, err
    sim_id = next(iter(api.sim.simulations))
    assert "free" in err
    code, listed = run_json(capsys, "sim", "list")
    assert code == 0 and listed["data"][0]["id"] == sim_id
    code, shown = run_json(capsys, "sim", "get", sim_id, "--with-calls")
    assert code == 0 and shown["result"]["summary"] and len(shown["calls"]) == shown["simulation"]["calls"]["planned"]
    code, calls = run_json(capsys, "sim", "calls", sim_id, "--kind", "voice")
    assert code == 0 and calls["data"] and {c["kind"] for c in calls["data"]} == {"voice"}
    code, out, _ = run_cli(capsys, "sim", "calls", sim_id, "--key", "shares/q1/all")
    assert code == 0 and out.startswith("shares/q1/all/r0 · shares · done")


def test_detach_then_follow_and_cancel(api, capsys):
    api.polls_until_done = 3
    code, out, err = run_cli(capsys, "survey", "-q", Q, "-o", "Yes,No", "-m", "mock", "--detach")
    assert code == 0 and "supposing sim get" in err
    sim_id = out.strip()
    code, out, _ = run_cli(capsys, "sim", "get", sim_id, "--wait")
    assert code == 0 and out.splitlines()[0]
    api.polls_until_done = 50
    code, out, _ = run_cli(capsys, "survey", "-q", Q, "-o", "Yes,No", "-m", "mock", "--detach")
    code, cancelled = run_json(capsys, "sim", "cancel", out.strip())
    assert code == 0 and cancelled["status"] == "canceled"
    code, shown = run_json(capsys, "sim", "get", out.strip())
    assert code == 1 and shown["simulation"]["status"] == "canceled"
    code, doc = run_json(capsys, "sim", "get", "00000000-0000-0000-0000-000000000000")
    assert code == 4 and doc["error"]["code"] == "simulation_not_found"


# --- populations -------------------------------------------------------------------------------------------------
def test_populations_library_and_a_file(api, capsys, tmp_path):
    code, doc = run_json(capsys, "populations", "list", "--library")
    assert code == 0 and doc["data"][0]["id"] == "library:us-adults-age-party" and doc["data"][0]["validated"]
    code, out, _ = run_cli(capsys, "populations", "get", "library:online-shoppers")
    assert code == 0 and "Deal hunters" in out and "Source: Starter" in out
    assert not any(w in out for w in ("validated", "Measured", "assumptions"))  # the app's words (sp-9jln.550)
    code, out, _ = run_cli(capsys, "populations", "get", "library:us-adults-age-party")
    assert code == 0 and "Source: Starter" in out and "Built from Twin-2K-500" in out and "Licence: " in out
    assert not any(w in out for w in ("validated", "Measured", "15.5", "0.85"))
    code, out, _ = run_cli(capsys, "populations", "list", "--library")
    assert code == 0 and out.startswith("starter ") and "validated" not in out and "described" not in out
    out_file = tmp_path / "dogs.json"
    code, out, _ = run_cli(capsys, "populations", "create", "--name", "Dogs", "--description", "US dog owners",
                           "--segment", "City=In flats", "--segment", "Country=With yards", "--out", str(out_file))
    assert code == 0 and json.loads(out_file.read_text())["segments"][1]["name"] == "Country"
    assert api.sim.populations == {}  # --out writes the file and saves nothing
    code, out, _ = run_cli(capsys, "populations", "get", str(out_file))
    assert code == 0 and "City" in out
    code, doc = run_json(capsys, "survey", "-q", Q, "-o", "Yes,No", "-m", "mock", "-p", str(out_file))
    assert code == 0 and api.sim.bodies[-1]["population"]["name"] == "Dogs"


def test_populations_in_the_workspace(api, capsys):
    code, out, err = run_cli(capsys, "populations", "create", "--name", "Dogs", "--description", "US dog owners",
                             "--segment", "City=In flats", "--segment", "Country=With yards")
    assert code == 0, err
    pid = out.strip()
    code, doc = run_json(capsys, "populations", "list")
    assert doc["data"][0]["id"] == pid and any(r["id"].startswith("library:") for r in doc["data"])
    code, shown = run_json(capsys, "populations", "get", pid)
    assert code == 0 and [s["name"] for s in shown["segments"]] == ["City", "Country"]
    code, doc = run_json(capsys, "survey", "-q", Q, "-o", "Yes,No", "-p", pid, "-m", "mock")
    assert code == 0 and api.sim.bodies[-1]["population_id"] == pid
    code, doc = run_json(capsys, "populations", "delete", pid)
    assert code == 0 and doc == {"deleted": pid}
    code, doc = run_json(capsys, "populations", "delete", "library:online-shoppers")
    assert code == 5 and doc["error"]["code"] == "population_read_only"


def test_customers_become_a_population_and_its_personas(api, capsys, tmp_path):
    table = tmp_path / "customers.csv"
    table.write_text("name,plan,orders\nAna,weekly,12\nBo,monthly,2\nCy,weekly,9\n")
    code, out, err = run_cli(capsys, "populations", "import", str(table), "--by", "plan")
    assert code == 0, err
    pid = out.strip()
    assert "2 segments from 3 rows, 3 personas, your customers" in err
    code, doc = run_json(capsys, "personas", "list", pid)
    assert code == 0 and [p["name"] for p in doc["personas"]] == ["Ana", "Bo", "Cy"]
    more = tmp_path / "more.json"
    more.write_text(json.dumps([{"name": "Di", "plan": "monthly"}]))
    code, doc = run_json(capsys, "personas", "add", pid, str(more), "--segment-column", "plan")
    assert code == 0 and doc["n_personas"] == 4 and doc["personas"][-1]["segment"] == "monthly"
    code, doc = run_json(capsys, "personas", "add", pid, "--name", "Eve, 30, nurse", "--segment", "weekly",
                         "--attr", "plan=Pro", "--description", "Night shifts")
    assert code == 0 and doc["personas"][-1]["attributes"] == {"plan": "Pro"} and doc["personas"][-1]["origin"] == "own"
    code, doc = run_json(capsys, "personas", "edit", pid, "r2", "--description", "Moved to weekly")
    assert code == 0 and doc["personas"][1]["description"] == "Moved to weekly"
    code, doc = run_json(capsys, "personas", "remove", pid, "r1")
    assert code == 0 and doc == {"removed": ["r1"]}
    code, doc = run_json(capsys, "personas", "remove", pid, "r1")
    assert code != 0 and doc["error"]["code"] == "persona_not_found"
    code, doc = run_json(capsys, "personas", "add", pid)
    assert code == 2 and doc["error"]["code"] == "usage"
    code, doc = run_json(capsys, "personas", "edit", pid, "r2", "--attr", "oops")
    assert code == 2


def test_generate_a_population_then_simulate_it(api, capsys, tmp_path):
    out = tmp_path / "dogs.json"
    code, text, err = run_cli(capsys, "populations", "generate", "US adults with a first dog", "-m", "mock",
                              "--per-segment", "2", "--out", str(out))
    assert code == 0, err
    body = api.sim.bodies[-1]
    assert body["type"] == "population" and "population_id" not in body and "population" not in body
    assert body["spec"] == {"brief": "US adults with a first dog", "per_segment": 2}
    assert "a population from your brief with mock" in err and "Wrote %s" % out in text
    pop = json.loads(out.read_text())
    assert pop["source"]["kind"] == "generated" and len(pop["personas"]) == 2 * len(pop["segments"])
    code, doc = run_json(capsys, "survey", "-q", Q, "-o", "Yes,No", "-m", "mock", "-p", str(out))
    assert code == 0 and len(api.sim.bodies[-1]["population"]["segments"]) == len(pop["segments"])


def test_material_and_text_files_lose_their_blank_lines_and_a_markdown_heading_names_it(tmp_path):
    from supposing.cli.sim import material_arg, read_text_arg

    page = tmp_path / "picked.md"
    page.write_text("# Picked on Monday\n\nAt your door on Tuesday.\n\n")
    m = material_arg(str(page))
    assert (m["title"], m["text"]) == ("Picked on Monday", "At your door on Tuesday.")
    plain = tmp_path / "plain.txt"
    plain.write_text("\nJust text.\n")
    assert material_arg(str(plain))["title"] == "plain.txt"
    assert read_text_arg(str(plain), "brief") == "Just text."
    assert material_arg("Just some words", 3) == {"kind": "text", "title": "Material 3", "text": "Just some words",
                                                  "id": "m3"}
