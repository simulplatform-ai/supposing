"""The cloud client's simulations and populations, against the fake API (results from data/sim.json, which the private
engine keeps current)."""
from __future__ import annotations

import asyncio

import pytest
from fake_api import KEY, FakeAPI
from fake_sim_api import DATA

from supposing.cloud import AsyncClient, Client, CloudError, described
from supposing.cloud.sim import simulation_body

ASK = {"type": "survey", "population": "library:online-shoppers", "question": "Would you pay $9 a month for this?",
       "options": ["Yes", "No"]}


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPPOSING_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.delenv("SUPPOSING_API_KEY", raising=False)


def make(api: FakeAPI) -> Client:
    return Client(KEY, "http://fake", transport=api.transport())


def test_the_request_body_from_a_spec():
    pop = described("US adults who cook", {"Couples": "Two adults", "Families": "With children"})
    assert simulation_body(ASK) == {"type": "survey", "population_id": "library:online-shoppers",
                                    "spec": {"question": ASK["question"], "options": ["Yes", "No"]}}
    body = simulation_body({**ASK, "population": pop}, model="claude_cli:haiku", name="n", max_cost_usd=0.5)
    assert body["population"]["segments"][0] == {"name": "Couples", "description": "Two adults"}
    assert "population_id" not in body and body["max_cost_usd"] == 0.5
    assert body["model"] == {"provider": "claude_cli", "model": "haiku"}
    assert simulation_body({**ASK, "population": "Dog owners in Ohio"})["population"] == {
        "name": "", "description": "Dog owners in Ohio", "segments": [], "source": {"kind": "described"}}
    assert simulation_body(ASK, model="anthropic/claude-opus-5.5")["model"] == "anthropic/claude-opus-5.5"
    uuid_ref = "0b7e1f9e-2f0c-4a5e-9a51-8c1a7b0c2d3e"
    assert simulation_body({**ASK, "population": uuid_ref})["population_id"] == uuid_ref
    with pytest.raises(CloudError) as e:
        simulation_body({"question": "?"})
    assert e.value.code == "invalid_spec" and "supposing sim types" in (e.value.hint or "")
    with pytest.raises(CloudError) as e:
        simulation_body({**ASK, "population": 3})
    assert e.value.code == "invalid_population" and e.value.hint


def test_populations_library_and_the_workspaces_own():
    api = FakeAPI()
    with make(api) as c:
        lib = c.populations.library()
        assert lib[0].id == "library:us-adults-age-party" and lib[0].library and lib[0].validated
        shoppers = c.populations.get("library:online-shoppers")
        assert shoppers.n_segments == len(shoppers.segments) == 4
        mine = c.populations.create(described("Dog owners", {"City": "In flats", "Country": "With yards"}),
                                    name="Dog owners")
        assert mine.name == "Dog owners" and mine.n_segments == 2 and not mine.library
        assert api.requests[-1].method == "POST" and "track_record" not in mine.body()
        assert c.populations.create("Cat owners in Leeds").description == "Cat owners in Leeds"
        assert [p.id for p in c.populations.list().data][1] == mine.id
        assert c.populations.update(mine.id, size=5000).size == 5000
        with pytest.raises(CloudError) as e:
            c.populations.delete("library:online-shoppers")
        assert e.value.code == "population_read_only"
        c.populations.delete(mine.id)
        with pytest.raises(CloudError) as e:
            c.populations.get(mine.id)
        assert e.value.code == "population_not_found" and e.value.status == 404


def test_estimate_create_wait_and_read_the_result():
    api = FakeAPI(polls_until_done=3)
    made = DATA["results"]["one_question"]
    with make(api) as c:
        assert "survey" in c.simulations.types()
        free = c.simulations.estimate(ASK, model="mock")
        assert free.max_usd == 0 and not free.billed and free.calls == made["planned"] and free.can_start
        assert free.describe().startswith("%d model calls, free" % free.calls)
        paid = c.simulations.estimate(ASK)
        assert paid.billed and paid.max_usd == pytest.approx(paid.calls * api.price)
        assert "held from credit" in paid.describe() and paid.by_level[0].level == "quick"

        sim = c.simulations.create(ASK, model="mock", name="Nine dollars")
        assert sim.status == "queued" and sim.name == "Nine dollars" and sim.population_id == "library:online-shoppers"
        seen: list[str] = []
        done = c.simulations.wait(sim.id, on_progress=lambda s: seen.append(s.status), poll_interval=0)
        assert seen == ["running", "running", "done"] and done.finished
        assert done.summary == made["result"]["summary"] and done.cautions == made["result"]["cautions"]
        assert done.result and done.result["questions"][0]["segments"][0]["name"] == "Deal hunters"
        assert c.simulations.result(sim.id) == made["result"]
        assert [s.id for s in c.simulations.list(type="survey").data] == [sim.id]

        calls = c.simulations.all_calls(sim.id)
        assert len(calls) == made["planned"] and calls[0].reply
        assert not hasattr(calls[0], "system") and not hasattr(calls[0], "user")  # replies only (sp-9jln.516)
        shares = c.simulations.calls(sim.id, kind="shares", limit=2)
        assert len(shares.data) == 2 and shares.next_cursor and all(x.kind == "shares" for x in shares.data)


def test_run_anchors_outcome_cancel_delete():
    api = FakeAPI(polls_until_done=1)
    with make(api) as c:
        sim = c.simulations.run(ASK, model="mock", poll_interval=0)
        assert sim.summary and sim.result and sim.type == "survey" and sim.status == "done"
        anchored = c.simulations.anchors(sim.id, {"q1": {"shares": [0.38, 0.62]}})
        assert anchored.spec["anchors"] == {"q1": {"shares": [0.38, 0.62]}}
        assert c.simulations.outcome(sim.id, {"q1": {"shares": [0.4, 0.6]}}).outcome == {"q1": {"shares": [0.4, 0.6]}}

        api.polls_until_done = 10
        running = c.simulations.create(ASK, model="mock")
        assert c.simulations.result(running.id, wait=False) == {}  # nothing yet: the result is partial while it runs
        assert c.simulations.cancel(running.id).status == "canceled"
        with pytest.raises(CloudError) as e:
            c.simulations.anchors(running.id, {"q1": {"shares": [0.5, 0.5]}})
        assert e.value.code == "simulation_not_done"
        c.simulations.delete(running.id)
        with pytest.raises(CloudError) as e:
            c.simulations.get(running.id)
        assert e.value.code == "simulation_not_found"
        with pytest.raises(CloudError) as e:
            c.simulations.create({**ASK, "options": ["Yes"]}, model="mock")
        assert e.value.code == "invalid_request" and e.value.status == 422


def test_credit_and_cap_refusals():
    api = FakeAPI()
    api.balance = 0.001
    with make(api) as c:
        est = c.simulations.estimate(ASK)
        assert not est.can_start and est.blockers[0]["code"] == "insufficient_credit"
        with pytest.raises(CloudError) as e:
            c.simulations.create(ASK)
        assert e.value.code == "insufficient_credit" and e.value.status == 402
        api.balance = 10
        est = c.simulations.estimate(ASK, max_cost_usd=0.0001)
        assert [b["code"] for b in est.blockers] == ["cost_cap_too_low"]
        assert c.simulations.estimate(ASK, max_cost_usd=0.01).max_usd == 0.01  # the hold is capped


def test_wait_timeout_says_it_keeps_running():
    api = FakeAPI(polls_until_done=100)
    with make(api) as c:
        sim = c.simulations.create(ASK, model="mock")
        with pytest.raises(CloudError) as e:
            c.simulations.wait(sim.id, timeout=0.01, poll_interval=0.005)
        assert e.value.code == "wait_timeout" and "supposing sim get" in (e.value.hint or "")


def test_no_key_is_an_error_with_the_way_to_get_one():
    with Client(api_url="http://fake", transport=FakeAPI().transport()) as c, pytest.raises(CloudError) as e:
        c.simulations.estimate(ASK)
    assert e.value.code == "no_api_key" and "supposing login" in (e.value.hint or "")


def test_async_client_reads_the_same():
    api = FakeAPI(polls_until_done=2)

    async def go():
        async with AsyncClient(KEY, "http://fake", transport=api.async_transport()) as c:
            lib = await c.populations.library()
            sim = await c.simulations.run(ASK, model="mock", poll_interval=0)
            result = await c.simulations.result(sim.id)
            page = await c.simulations.list()
            return lib, sim, result, page

    lib, sim, result, page = asyncio.run(go())
    assert lib[0].library and sim.summary and result["summary"] == sim.summary and page.data[0].status == "done"


PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 16
REACT = {"type": "reactions", "population": "library:online-shoppers", "per_segment": 1, "materials": [
    {"kind": "text", "title": "Ad", "text": "Fresh meals in ten minutes, delivered."}]}


def test_images_are_uploaded_once_and_shown_by_id(tmp_path):
    import base64

    api = FakeAPI(polls_until_done=1)
    (tmp_path / "box.png").write_bytes(PNG)
    with make(api) as c:
        img = c.images.upload(tmp_path / "box.png")
        assert img.name == "box.png" and img.url and c.images.get(img.id).id == img.id
        inline = {"media_type": "image/png", "data": base64.b64encode(PNG).decode()}
        spec = {**REACT, "materials": [*REACT["materials"], {"kind": "image", "title": "Box", "images": [inline]},
                                       {"kind": "image", "title": "Again", "images": [{"id": img.id}]}]}
        sim = c.simulations.run(spec, model="mock", poll_interval=0)
        assert sim.status == "done"
        sent = api.sim.bodies[-1]["spec"]["materials"]
        assert sent[1]["images"] == [{"id": list(api.sim.images)[-1]}] and sent[2]["images"] == [{"id": img.id}]
        assert "data" not in str(api.sim.bodies)  # no image went inline
        with pytest.raises(CloudError) as e:
            c.images.upload(tmp_path / "missing.png")
        assert e.value.code == "invalid_image" and e.value.hint
        with pytest.raises(CloudError) as e:
            c.simulations.estimate({**REACT, "materials": [{"kind": "image", "images": [{"id": "nope"}]}]})
        assert e.value.code == "image_not_found"


def test_async_client_uploads_inline_images_too():
    import base64

    api = FakeAPI(polls_until_done=1)
    inline = {"media_type": "image/png", "data": base64.b64encode(PNG).decode()}
    spec = {**REACT, "materials": [{"kind": "image", "title": "Box", "images": [inline]}]}

    async def go():
        async with AsyncClient(KEY, "http://fake", transport=api.async_transport()) as c:
            return await c.simulations.estimate(spec, model="mock")

    assert asyncio.run(go()).calls > 0
    assert api.sim.bodies[-1]["spec"]["materials"][0]["images"] == [{"id": list(api.sim.images)[0]}]


CHAT = DATA["results"]["chat"]["result"]
Q = "Would you pay $9 a month for this?"


def test_a_chat_starts_free_then_each_message_is_answered_by_every_segment():
    api = FakeAPI(polls_until_done=2)
    with make(api) as sp:
        est = sp.chats.estimate(Q, population="library:online-shoppers")
        assert est.calls == 4 and est.billed and est.can_send and est.max_usd and "4 model calls" in est.describe()
        assert api.sim.bodies[-1] == {"population_id": "library:online-shoppers", "text": Q}
        chat = sp.chats.create("library:online-shoppers", model="quick")
        assert chat.message_count == 0 and chat.population_id == "library:online-shoppers" and not chat.messages
        assert api.sim.bodies[-1] == {"population_id": "library:online-shoppers", "model": "quick"}
        seen: list[str] = []
        reply = sp.chats.send(chat.id, Q, poll_interval=0, on_progress=lambda m: seen.append(m.status))
        assert seen == ["running", "done"] and reply.finished and reply.text == Q
        assert reply.summary == CHAT["summary"] and reply.yes_no and reply.everyone is not None
        assert reply.everyone.label == CHAT["all"]["label"] and reply.everyone.share == CHAT["all"]["share"]
        first = reply.segments[0]
        assert first.name == "Deal hunters" and first.lean is not None and first.says and len(first.people) == 4
        assert {p.stance for p in first.people} <= {"yes", "no", "unsure"} and first.call_key == "seg/deal-hunters"
        assert sp.simulations.get(reply.simulation_id).type == "chat"  # its calls are the evidence
        assert sp.simulations.list().data == []  # a chat's simulations stay out of the list
        again = sp.chats.estimate("And at $12?", chat_id=chat.id)
        assert again.can_send and api.sim.bodies[-1] == {"chat_id": chat.id, "text": "And at $12?"}
        full = sp.chats.get(chat.id)
        assert full.message_count == 1 and full.messages[0].id == reply.id and full.people == 4
        assert full.title == Q and [s["name"] for s in full.segments][:1] == ["Deal hunters"]
        assert [c.id for c in sp.chats.list().data] == [chat.id]
        # only some segments (sp-9jln.495): the same field on the estimate and the message
        sp.chats.estimate("And at $12?", chat_id=chat.id, segment_ids=["deal-hunters"])
        assert api.sim.bodies[-1] == {"chat_id": chat.id, "text": "And at $12?", "segment_ids": ["deal-hunters"]}
        sp.chats.send(chat.id, "And at $12?", wait=False, segment_ids=["deal-hunters"])
        assert api.sim.bodies[-1] == {"text": "And at $12?", "segment_ids": ["deal-hunters"]}
        sp.chats.delete(chat.id)
        assert sp.chats.list().data == []
        with pytest.raises(CloudError) as e:
            sp.chats.get(chat.id)
        assert e.value.code == "chat_not_found" and e.value.status == 404


def test_a_chat_with_a_described_population_and_a_busy_chat():
    api = FakeAPI(polls_until_done=5)
    with make(api) as sp:
        chat = sp.chats.create(described("US adults who cook", {"Couples": "Two adults", "Families": "Kids"}))
        assert api.sim.bodies[-1]["population"]["segments"][1] == {"name": "Families", "description": "Kids"}
        first = sp.chats.send(chat.id, Q, wait=False)
        assert first.status == "queued" and first.summary is None
        with pytest.raises(CloudError) as e:
            sp.chats.send(chat.id, "And at $12?")
        assert e.value.code == "chat_busy" and e.value.hint
        assert sp.chats.estimate("And at $12?", chat_id=chat.id).blockers[0]["code"] == "chat_busy"
        with pytest.raises(CloudError) as e:
            sp.chats.wait(chat.id, first.id, poll_interval=0.01, timeout=0.001)
        assert e.value.code == "wait_timeout" and "supposing chats get %s" % chat.id in (e.value.hint or "")
        done = sp.chats.wait(chat.id, first.id, poll_interval=0)
        assert [s.name for s in done.segments] == ["Couples", "Families"] and done.finished
        with pytest.raises(CloudError) as e:
            sp.chats.create(None)
        assert e.value.code == "invalid_population"


def test_async_chats_read_the_same():
    api = FakeAPI(polls_until_done=1)

    async def go():
        async with AsyncClient(KEY, "http://fake", transport=api.async_transport()) as sp:
            chat = await sp.chats.create("library:online-shoppers")
            est = await sp.chats.estimate(Q, chat_id=chat.id)
            reply = await sp.chats.send(chat.id, Q, poll_interval=0)
            listed = await sp.chats.list()
            got = await sp.chats.get(chat.id)
            await sp.chats.delete(chat.id)
            return est, reply, listed, got

    est, reply, listed, got = asyncio.run(go())
    assert est.calls == 4 and reply.summary == CHAT["summary"] and listed.data[0].id == got.id
    assert got.messages[0].segments[0].people
