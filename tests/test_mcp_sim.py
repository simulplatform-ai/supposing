"""The simulation tools of the stdio MCP server, against the fake API (results from data/sim.json), and with no key."""
from __future__ import annotations

import pytest

pytest.importorskip("mcp")

from fake_api import KEY, FakeAPI  # noqa: E402
from fake_sim_api import DATA  # noqa: E402
from mcp import Client  # noqa: E402

from supposing.cli.sim import SIM_TOOLS  # noqa: E402
from supposing.cloud import AsyncClient  # noqa: E402
from supposing.mcp_server import CloudBackend, LocalBackend, build_server  # noqa: E402
from supposing.mcp_sim import CloudSimBackend, NoKeySimBackend  # noqa: E402

MOCK = "mock"
Q = "Would you pay $9 a month for this?"
RANKING = {"list_samples", "rank_documents", "get_run", "cancel_run", "get_results", "compare_options"}
ASK = DATA["results"]["one_question"]
CHAT = DATA["results"]["chat"]["result"]


def text(res) -> str:
    return res.content[0].text


def no_key() -> Client:
    return Client(build_server(LocalBackend(), NoKeySimBackend()), raise_exceptions=True)


def cloud(api: FakeAPI) -> Client:
    return Client(build_server(CloudBackend(AsyncClient(KEY, "http://fake", transport=api.async_transport()))),
                  raise_exceptions=True)


def local_ranking_cloud_sims(api: FakeAPI) -> Client:
    """`supposing mcp --local` with a key: ranking on this machine, simulations on the API."""
    sims = CloudSimBackend(AsyncClient(KEY, "http://fake", transport=api.async_transport()))
    return Client(build_server(LocalBackend(), sims), raise_exceptions=True)


@pytest.fixture(autouse=True)
def quick_polls(monkeypatch):
    monkeypatch.setattr("supposing.mcp_sim.POLL_SECONDS", 0.0)


async def test_the_simulation_tools_say_when_to_use_them_and_what_they_cost():
    async with no_key() as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        instructions = client.instructions
    added = set(tools) - RANKING
    assert added == set(SIM_TOOLS)  # every tool, with or without a key
    for name in added:
        t = tools[name]
        assert t.title and t.annotations is not None and t.annotations.destructive_hint is False, name
        assert len(t.description or "") > 150, name
        assert any(w in t.description for w in ("cost", "Free", "calls", "spent", "spend")), name  # what it costs
        spends = t.annotations.read_only_hint is False and name not in ("create_population", "cancel_simulation",
                                                                         "import_population", "add_personas",
                                                                         "edit_persona")
        props = t.input_schema["properties"]
        assert spends == ("max_cost_usd" in props), name  # every spending tool takes a cap
        if spends:
            assert {"estimate_only", "wait_seconds", "model", "population"} <= set(props), name
    assert "\n\nSimulations: how would these people respond" in (instructions or "")
    assert tools["get_simulation"].annotations.read_only_hint and tools["list_populations"].annotations.read_only_hint


async def test_no_key_says_how_to_get_one():
    async with no_key() as client:
        for tool, args in (("ask_population", {"message": Q}), ("list_populations", {}), ("list_simulations", {})):
            res = await client.call_tool(tool, args)
            assert res.is_error and "no_api_key" in text(res) and "supposing login" in text(res), tool


async def test_ask_a_population_then_the_same_people_again():
    api = FakeAPI(polls_until_done=1)
    async with cloud(api) as client:
        res = await client.call_tool("ask_population", {"message": Q, "model": MOCK,
                                                        "population": "library:online-shoppers"})
        assert not res.is_error, text(res)
        data = res.structured_content
        chat_id, msg = data["chat_id"], data["message"]
        assert msg["status"] == "done" and msg["summary"] == CHAT["summary"] and text(res).startswith(CHAT["summary"])
        assert "Leans, each the model's own estimate" in text(res) and "- Everyone: split" in text(res)
        assert "Deal hunters:\n- " in text(res) and 'ask_population(chat_id="%s"' % chat_id in text(res)
        assert api.sim.bodies[-3] == {"population_id": "library:online-shoppers", "model": "mock", "text": Q}
        assert api.sim.bodies[-2] == {"population_id": "library:online-shoppers", "model": "mock"}  # the chat
        res = await client.call_tool("ask_population", {"message": "And at $12?", "chat_id": chat_id})
        assert not res.is_error and res.structured_content["message"]["seq"] == 2, text(res)
        assert api.sim.bodies[-2] == {"chat_id": chat_id, "text": "And at $12?"}
        got = await client.call_tool("get_simulation", {"simulation_id": res.structured_content["message"]
                                                        ["simulation_id"], "include_calls": True})
        assert not got.is_error and len(got.structured_content["calls"]) == 4  # the evidence
        res = await client.call_tool("ask_population", {"message": "Hi", "chat_id": chat_id, "model": "quick"})
        assert res.is_error and "keeps the population and the model" in text(res)
        res = await client.call_tool("ask_population", {"message": "Hi", "population": "none"})
        assert res.is_error and "with a population" in text(res)

async def test_estimate_only_starts_nothing_and_the_default_population_is_named():
    api = FakeAPI()
    async with cloud(api) as client:
        res = await client.call_tool("ask_population", {"message": Q, "model": MOCK, "estimate_only": True})
        est = res.structured_content["estimate"]
        assert text(res).startswith("Estimate: %d model calls, free" % est["calls"]) and api.sim.chats == {}
        assert api.sim.bodies[-1]["population_id"] == "library:us-adults-age-party"
        res = await client.call_tool("estimate_simulation", {"type": "experiment", "model": MOCK, "spec": {
            "offer": "A kit at {price}", "scenarios": [{"price": "$9"}, {"price": "$12"}], "decision": "Buy?"}})
        assert not res.is_error and res.structured_content["estimate"]["type"] == "experiment"


async def test_your_own_population_then_a_survey_an_experiment_and_reactions():
    api = FakeAPI(polls_until_done=1)
    async with local_ranking_cloud_sims(api) as client:
        made = await client.call_tool("create_population", {
            "name": "Dog owners", "description": "US adults with a dog",
            "segments": [{"name": "City", "description": "Live in flats"},
                         {"name": "Country", "description": "Have a yard", "weight": 2}]})
        assert not made.is_error, text(made)
        pid = made.structured_content["population"]["id"]
        assert api.sim.populations[pid]["segments"][1] == {"name": "Country", "description": "Have a yard",
                                                           "weight": 2.0}
        listed = await client.call_tool("list_populations", {})
        assert listed.structured_content["data"][0]["id"] == pid
        assert any(p["id"] == "library:online-shoppers" for p in listed.structured_content["data"])
        sources = {p["id"]: p["source"] for p in listed.structured_content["data"]}  # the app's words (sp-9jln.550)
        assert sources[pid] == "Described by you" and sources["library:online-shoppers"] == "Starter"
        assert all("validated" not in p for p in listed.structured_content["data"])
        res = await client.call_tool("run_survey", {"population": pid, "model": MOCK, "questions": [
            {"text": "Would you try it?", "options": ["Yes", "No"]}, {"text": "What would stop you?"}]})
        assert not res.is_error, text(res)
        assert api.sim.bodies[-1]["population_id"] == pid and len(api.sim.bodies[-1]["spec"]["questions"]) == 2
        res = await client.call_tool("run_experiment", {
            "offer": "A dog-walking plan at {price} a month", "decision": "Would you sign up?", "model": MOCK,
            "population": pid, "objective": "revenue",
            "scenarios": [{"values": {"price": "$29"}, "value": 29}, {"values": {"price": "$39"}, "value": 39}]})
        assert not res.is_error, text(res)
        assert [s["value"] for s in api.sim.bodies[-1]["spec"]["scenarios"]] == [29, 39]
        res = await client.call_tool("get_reactions", {"population": pid, "model": MOCK, "per_segment": 1,
                                                       "materials": [{"title": "Ad", "text": "Walks while you work."}]})
        assert not res.is_error, text(res)
        assert api.sim.bodies[-1]["spec"]["materials"][0]["title"] == "Ad"
        res = await client.call_tool("run_simulation", {"type": "survey", "model": MOCK,
                                                        "spec": {"question": Q, "options": ["Yes"]}})
        assert res.is_error and "invalid_request" in text(res)
        res = await client.call_tool("get_simulation", {"simulation_id": "00000000-0000-0000-0000-000000000000"})
        assert res.is_error and "simulation_not_found" in text(res)


async def test_any_type_from_its_spec_and_cancel():
    api = FakeAPI(polls_until_done=1)
    async with cloud(api) as client:
        res = await client.call_tool("run_simulation", {"type": "population", "model": MOCK,
                                                        "spec": {"brief": "US adults with a first dog"}})
        assert not res.is_error, text(res)
        body = api.sim.bodies[-1]
        assert body["type"] == "population" and "population_id" not in body and "population" not in body
        res = await client.call_tool("run_simulation", {"type": "market", "model": MOCK, "spec": {"periods": 6}})
        assert not res.is_error and "Customers after 6 months" in text(res)
        api.polls_until_done = 50
        res = await client.call_tool("run_survey", {"questions": [{"text": Q, "options": ["Yes", "No"]}],
                                                    "model": MOCK, "wait_seconds": 0})
        sim_id = res.structured_content["simulation"]["id"]
        assert "get_simulation(simulation_id=%s)" % sim_id in text(res)
        res = await client.call_tool("cancel_simulation", {"simulation_id": sim_id})
        assert not res.is_error and res.structured_content["simulation"]["status"] == "canceled"


async def test_cap_too_low_returns_the_estimate_and_starts_nothing():
    api = FakeAPI(polls_until_done=1)
    async with cloud(api) as client:
        survey = {"questions": [{"text": Q, "options": ["Yes", "No"], "anchor": [38, 62]}]}
        res = await client.call_tool("run_survey", {**survey, "max_cost_usd": 0.0001})
        assert not res.is_error, text(res)
        assert res.structured_content["started"] is False and text(res).startswith("Not started: it can cost up to")
        assert "max_cost_usd=" in text(res) and api.sim.simulations == {}
        res = await client.call_tool("ask_population", {"message": Q, "max_cost_usd": 0.0001})
        assert not res.is_error and res.structured_content["started"] is False and api.sim.chats == {}
        res = await client.call_tool("run_survey", {**survey, "population": "library:online-shoppers"})
        assert not res.is_error, text(res)
        assert res.structured_content["simulation"]["status"] == "done"
        body = api.sim.bodies[-1]
        assert body["population_id"] == "library:online-shoppers" and body["max_cost_usd"] == 1.0
        assert body["spec"]["anchors"] == {"q1": {"shares": [0.38, 0.62]}}
        assert body["spec"]["questions"] == [{"id": "q1", "text": Q, "options": ["Yes", "No"]}]


async def test_credit_short_is_an_error_with_its_code():
    api = FakeAPI()
    api.balance = 0.00001
    async with cloud(api) as client:
        res = await client.call_tool("ask_population", {"message": Q, "max_cost_usd": 5})
        assert res.is_error and "insufficient_credit" in text(res) and api.sim.chats == {}
        res = await client.call_tool("run_survey", {"questions": [{"text": Q}], "max_cost_usd": 5})
        assert res.is_error and "insufficient_credit" in text(res)
        made = await client.call_tool("create_population", {"name": "Dogs", "description": "US dog owners"})
        assert not made.is_error and made.structured_content["population"]["id"] in {
            p["id"] for p in (await client.call_tool("list_populations", {})).structured_content["data"]}


async def test_variants_read_like_the_app():
    api = FakeAPI(polls_until_done=1)
    async with cloud(api) as client:
        res = await client.call_tool("test_variants", {"variants": ["Bike repair, done right", "Fixed by tonight",
                                                                    "Mobile mechanics near you"],
                                                       "decision": "Which ad would you click?", "model": MOCK,
                                                       "population": "library:online-shoppers"})
        assert not res.is_error, text(res)
        data = res.structured_content
        assert len(api.sim.bodies[-1]["spec"]["variants"]) == 3
        assert text(res).startswith(data["summary"]) and "Each segment's first choice" in text(res)


async def test_a_server_that_fetches_nothing_refuses_page_urls():
    from mcp.server import MCPServer

    from supposing.mcp_sim import register_sim_tools

    api = FakeAPI()
    server = MCPServer("t")
    register_sim_tools(server, CloudSimBackend(AsyncClient(KEY, "http://fake", transport=api.async_transport())),
                       read_page=None)
    async with Client(server, raise_exceptions=True) as client:
        res = await client.call_tool("get_reactions", {"materials": [{"url": "https://example.com"}]})
        assert res.is_error and "does not fetch pages" in text(res)
