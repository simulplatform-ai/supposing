from __future__ import annotations

import json
import stat

import httpx
import pytest
from fake_api import KEY, FakeAPI

from supposing.cloud import AsyncClient, Client, CloudError, config_path, resolve, run_body, write_config


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPPOSING_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.delenv("SUPPOSING_API_KEY", raising=False)
    monkeypatch.delenv("SUPPOSING_API_URL", raising=False)


@pytest.fixture
def docs(tmp_path):
    d = tmp_path / "docs"
    (d / "sub").mkdir(parents=True)
    (d / "a.md").write_text("Alpha proposal")
    (d / "b.txt").write_text("Beta proposal")
    (d / "sub" / "c.html").write_text("<p>Gamma</p>")
    (d / "empty.md").write_text("  ")
    (d / "image.png").write_bytes(b"\x89PNG")
    (d / ".hidden.md").write_text("ignored")
    return d


def make(api: FakeAPI, **kw) -> Client:
    return Client(KEY, "http://fake", transport=api.transport(), **kw)


def test_push_estimate_run_wait_results(docs):
    api = FakeAPI(polls_until_done=3)
    with make(api) as sp:
        ds = sp.datasets.push(docs)
        assert ds.name == "docs" and ds.n_items == 3
        assert [i.source_id for i in sp.datasets.iter_items(ds.id)] == ["a.md", "b.txt", "c.html"]  # uploaded: file names
        assert {s["path"] for s in ds.skipped} == {"empty.md", "image.png"}

        est = sp.runs.estimate(ds.id, "Which is best?", judge="mock", rounds=2)
        assert est.calls_max == 12 and est.describe() == "3 items, 3 to 12 judge calls, free, about 12 seconds"

        run = sp.runs.create(ds.id, "Which is best?", judge="mock", rounds=2, max_cost_usd=1.0)
        assert run.status == "queued" and run.type == "ranking" and run.config["rubric"] == "Which is best?"
        seen = []
        run = sp.runs.wait(run.id, on_progress=lambda r: seen.append(r.status), poll_interval=0)
        assert seen == ["running", "running", "done"] and run.finished
        assert any(r.url.path.endswith("/events") for r in api.requests)

        res = sp.runs.results(run.id)
        assert res.final and res.summary == "%s ranks first." % res.leaderboard[0].title
        assert [e.source_id for e in res.leaderboard] == ["a.md", "b.txt", "c.html"]
        assert res.leaderboard[0].rank_hi == 1 and res.interval == "90%"
        assert sp.datasets.list().data[0].id == ds.id
        assert [d.id for d in sp.datasets.iter()] == [ds.id]


def test_run_body_shape():
    body = run_body("ds1", "Clearer?", judge="mock", rounds=3, top_n=2, seed=None)
    assert body == {"type": "ranking", "dataset_id": "ds1", "judge": "mock",
                    "ranking": {"rubric": "Clearer?", "rounds": 3, "top_n": 2}}
    with pytest.raises(TypeError):
        run_body("ds1", "x", round=3)


def test_errors_carry_code_and_hint():
    api = FakeAPI()
    with make(api) as sp, pytest.raises(CloudError) as e:
        sp.datasets.get("nope")
    assert e.value.code == "dataset_not_found" and e.value.status == 404
    assert e.value.hint == "List datasets to find its id."
    assert str(e.value) == "Dataset not found. List datasets to find its id."


def test_bad_key_and_no_key():
    api = FakeAPI()
    with Client("sp_wrong", "http://fake", transport=api.transport()) as sp, pytest.raises(CloudError) as e:
        sp.me()
    assert e.value.code == "unauthorized"
    with Client(api_url="http://fake", transport=api.transport()) as sp, pytest.raises(CloudError) as e:
        sp.me()
    assert e.value.code == "no_api_key" and "supposing login" in (e.value.hint or "")
    assert not api.requests[1:]  # no request without a key
    with Client("sp_cut\u2026", "http://fake", transport=api.transport()) as sp:
        with pytest.raises(CloudError) as e:
            sp.me()
        assert e.value.code == "invalid_api_key" and "cut short" in e.value.message
        sp.pricing()  # calls that need no key still work
    assert len(api.requests) == 2


def test_fastapi_default_error_shapes():
    r = httpx.Response(422, json={"detail": [{"loc": ["body", "ranking", "rubric"], "msg": "Field required"}]})
    e = CloudError.from_response(r)
    assert e.code == "invalid_request" and e.details == [{"field": "ranking.rubric", "message": "Field required"}]
    e = CloudError.from_response(httpx.Response(404, json={"detail": "Run not found."}))
    assert e.code == "not_found" and e.message == "Run not found."
    e = CloudError.from_response(httpx.Response(500, text="oops"))
    assert e.code == "server_error" and e.hint


def test_a_post_is_retried_with_the_same_idempotency_key(monkeypatch, docs):
    """sp-m1d.38: every POST carries an Idempotency-Key, kept across its retries, so a dropped response or a 5xx is
    retried like a GET and the server replays the first answer instead of starting a second run."""
    monkeypatch.setattr("supposing.cloud.client.time.sleep", lambda s: None)
    api = FakeAPI()
    with make(api) as sp:
        api.fail_next = [503, 502]
        assert sp.me().via == "api_key"
        ds = sp.datasets.push(docs)
        api.requests.clear()
        api.fail_next = [503]
        run = sp.runs.create(ds.id, "x", judge="mock")
        posts = [r for r in api.requests if r.method == "POST" and r.url.path == "/v1/runs"]
        assert len(posts) == 2 and run.id
        keys = {r.headers.get("idempotency-key") for r in posts}
        assert len(keys) == 1 and None not in keys
        other = sp.runs.create(ds.id, "x", judge="mock")
        assert other.id != run.id
        assert api.requests[-1].headers["idempotency-key"] not in keys  # a new call, a new key


def test_a_dropped_response_is_retried(monkeypatch):
    monkeypatch.setattr("supposing.cloud.client.time.sleep", lambda s: None)
    seen: list[str | None] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.headers.get("idempotency-key"))
        if len(seen) == 1:
            raise httpx.ReadError("connection reset")
        return httpx.Response(201, json={"id": "ds1", "name": "d", "n_items": 1, "created_at": None, "items": []})

    with Client(KEY, "http://fake", transport=httpx.MockTransport(handler)) as sp:
        ds = sp.datasets.create("d", [{"title": "a", "text": "a"}])
    assert ds.id == "ds1" and len(seen) == 2 and seen[0] == seen[1] and seen[0]


def test_connection_error_says_where():
    def boom(req):
        raise httpx.ConnectError("refused")
    with Client(KEY, "http://nowhere:1", transport=httpx.MockTransport(boom), retries=0) as sp, \
            pytest.raises(CloudError) as e:
        sp.me()
    assert e.value.code == "connection_error" and "http://nowhere:1" in e.value.message


def test_wait_timeout():
    api = FakeAPI(polls_until_done=10**6)
    with make(api) as sp:
        ds = sp.datasets.create("d", [{"title": "a", "text": "a"}, {"title": "b", "text": "b"}])
        run = sp.runs.create(ds.id, "x")
        with pytest.raises(CloudError) as e:
            sp.runs.wait(run.id, poll_interval=0, timeout=0.01)
        assert e.value.code == "wait_timeout"


def test_wait_polls_when_the_server_refuses_another_stream():
    """A 429 on the event stream (too many open in the workspace) falls back to polling instead of failing."""
    api = FakeAPI()
    api.events = "busy"
    with make(api) as sp:
        ds = sp.datasets.create("d", [{"title": "a", "text": "a"}, {"title": "b", "text": "b"}])
        run = sp.runs.create(ds.id, "x")
        assert sp.runs.wait(run.id, poll_interval=0).status == "done"


async def test_async_wait_polls_when_the_server_refuses_another_stream():
    api = FakeAPI()
    api.events = "busy"
    async with AsyncClient(KEY, "http://fake", transport=api.async_transport()) as sp:
        ds = await sp.datasets.create("d", [{"title": "a", "text": "a"}, {"title": "b", "text": "b"}])
        run = await sp.runs.create(ds.id, "x")
        assert (await sp.runs.wait(run.id, poll_interval=0)).status == "done"


async def test_async_client(docs):
    api = FakeAPI()
    async with AsyncClient(KEY, "http://fake", transport=api.async_transport()) as sp:
        ds = await sp.datasets.push(docs)
        run = await sp.runs.create(ds.id, "Which is best?")
        run = await sp.runs.wait(run.id, poll_interval=0)
        assert run.status == "done"
        assert (await sp.runs.results(run.id)).leaderboard[0].source_id == "a.md"
        assert [d.id async for d in sp.datasets.iter()] == [ds.id]
        canceled = await sp.runs.cancel((await sp.runs.create(ds.id, "x")).id)
        assert canceled.status == "canceled"


def test_config_resolution(monkeypatch):
    assert resolve().source == "none" and resolve().api_url == "https://api.supposing.app"
    p = write_config("sp_file", "http://localhost:8000/")
    assert p == config_path() and stat.S_IMODE(p.stat().st_mode) == 0o600
    c = resolve()
    assert (c.api_key, c.api_url, c.source) == ("sp_file", "http://localhost:8000", "file")
    monkeypatch.setenv("SUPPOSING_API_KEY", "sp_env")
    assert resolve().source == "env" and resolve("sp_arg").api_key == "sp_arg"


def test_source_header_and_ephemeral():
    api = FakeAPI()
    with Client(KEY, "http://fake", transport=api.transport(), source="cli") as sp:
        ds = sp.datasets.create("d", [{"title": "a", "text": "a"}, {"title": "b", "text": "b"}], ephemeral=True)
        sp.runs.create(ds.id, "x", ephemeral=True)
    posts = [r for r in api.requests if r.method == "POST"]
    assert all(r.headers["supposing-source"] == "cli" for r in posts)
    assert all(json.loads(r.content)["ephemeral"] is True for r in posts)
    with make(api) as sp:  # the library itself sends no source: the API records "api"
        sp.me()
    assert "supposing-source" not in api.requests[-1].headers


def test_billing_and_pricing_client():
    api = FakeAPI()
    with make(api) as sp:
        b = sp.billing.get()
        assert (b.enabled, b.balance_usd, b.topup_url) == (True, 2.0, "https://app.test/billing")
        assert sp.billing.ledger().data[0].kind == "grant"
        assert sp.billing.checkout(25).url.startswith("https://checkout.test/")
        assert not hasattr(sp.billing, "portal")  # account settings: signed in on the web, not with a key
        assert sp.billing.subscribe().url == "https://checkout.test/cs_sub"  # the Subscription (sp-2mt.29)
    with Client(api_url="http://fake", transport=api.transport()) as anon:  # no key: pricing is public
        p = anon.pricing()
        assert p.pricing == "catalogue" and p.models[0]["id"] == "mistralai/mistral-nemo"
    with make(api) as sp:
        ds = sp.datasets.create("d", [{"title": "a", "text": "a"}, {"title": "b", "text": "b"}])
        est = sp.runs.estimate(ds.id, "x", judge="quick")
        assert est.billed and est.prices and est.prices.fixed and est.can_start and est.held_usd == est.cost_usd.max
        assert est.describe() == "2 items, 2 to 8 judge calls, about $0.02, at most $0.03 held from credit, about 12 seconds"
        api.refuse_runs_for_credit = True
        with pytest.raises(CloudError) as e:
            sp.runs.create(ds.id, "x")
        assert e.value.code == "insufficient_credit" and e.value.status == 402 and "billing" in (e.value.hint or "")


def test_a_short_rate_limit_is_waited_out_once(monkeypatch):
    import httpx

    from supposing.cloud import Client, CloudError

    waits: list[float] = []
    monkeypatch.setattr("supposing.cloud.client.time.sleep", waits.append)
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if req.url.path == "/v1/runs" and calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "4"}, json={
                "code": "rate_limited", "message": "Too many new runs. Try again in 4 seconds.", "hint": "Wait."})
        if req.url.path == "/v1/runs":
            return httpx.Response(429, headers={"Retry-After": "400"}, json={
                "code": "rate_limited", "message": "Too many new runs. Try again in 400 seconds.", "hint": "Wait."})
        return httpx.Response(404, json={"code": "not_found", "message": "x", "hint": None})

    with Client("sp_test", "http://fake", transport=httpx.MockTransport(handler)) as sp, \
            pytest.raises(CloudError) as exc:
        sp.runs.create("ds", "Better?", judge="mock")  # 4 s: waited once; then 400 s: reported
    assert waits == [4.0] and calls["n"] == 2
    assert exc.value.code == "rate_limited" and "400 seconds" in exc.value.message



def test_timestamps_parse_on_every_supported_python():
    from datetime import datetime, timezone

    from supposing.cloud.models import _dt

    want = datetime(2026, 11, 25, 10, 0, 0, 123450, tzinfo=timezone.utc)
    assert _dt("2026-11-25T10:00:00.12345Z") == want  # 5 fraction digits and a Z: refused by 3.9 and 3.10 as is
    assert _dt("2026-11-25T10:00:00.1234567+00:00") == datetime(2026, 11, 25, 10, 0, 0, 123456, tzinfo=timezone.utc)
    assert _dt("2026-11-25T10:00:00Z") == datetime(2026, 11, 25, 10, tzinfo=timezone.utc)
    assert _dt("not a date") is None and _dt(None) is None


def test_estimate_says_when_documents_would_be_cut():
    from supposing.cloud.models import Estimate

    base = {"type": "ranking", "n_items": 40, "calls": {"min": 10, "max": 20}, "tokens": {"input": 1, "output": 1},
            "cost_usd": {"max": 1.0, "min": 0.5}, "seconds": 10}
    assert Estimate.parse(base).long_note() is None
    cut = {**base, "long_items": {"max_chars": 60000, "count": 3, "longest_id": None, "longest_chars": 90000, "fits_model": True,
                                      "model_max_chars": 400000, "count_over_model": 0, "full_max_chars": 90000,
                                      "full_cost_usd": {"max": 1.4}}}
    note = Estimate.parse(cut).long_note()
    assert note and "3 of 40 documents are longer than 60,000 characters" in note and "--max-chars 90000" in note
    small = {**cut, "long_items": {**cut["long_items"], "fits_model": False, "model_max_chars": 30000,
                                       "full_max_chars": 30000, "count_over_model": 3}}
    note = Estimate.parse(small).long_note()
    assert note and "--max-chars 30000" in note and "larger context window" in note


def test_a_large_folder_goes_in_batches_into_one_dataset(tmp_path, monkeypatch):
    """sp-m1d.31: a folder over one request's limits is uploaded, then the rest added to the same dataset."""
    import supposing.cloud.client as client_mod

    monkeypatch.setattr(client_mod, "BATCH_FILES", 2)
    d = tmp_path / "many"
    d.mkdir()
    for i in range(5):
        (d / ("doc%d.md" % i)).write_text("Document number %d" % i)
    api = FakeAPI()
    with make(api) as sp:
        ds = sp.datasets.push(d)
    assert ds.n_items == 5 and len(api.uploads) == 1
    assert [kind for kind, _ in api.appends] == ["files", "files"]
    assert {i.title for i in sp_items(api, ds.id)} == {"doc%d" % i for i in range(5)}


def test_a_large_table_goes_in_batches_into_one_dataset(tmp_path, monkeypatch):
    import supposing.cloud.client as client_mod

    monkeypatch.setattr(client_mod, "BATCH_ITEMS", 3)
    f = tmp_path / "rows.jsonl"
    f.write_text("\n".join(json.dumps({"id": str(i), "text": "Row %d" % i}) for i in range(7)))
    api = FakeAPI()
    with make(api) as sp:
        ds = sp.datasets.push(f)
    assert ds.n_items == 7 and [kind for kind, _ in api.appends] == ["items", "items"]


def test_batches_keep_order_and_limits():
    from supposing.cloud.client import _batches

    assert _batches([5, 5, 5, 20, 1], lambda n: n, 10, 3) == [[5, 5], [5], [20], [1]]
    assert _batches([1, 1, 1, 1], lambda n: n, 100, 3) == [[1, 1, 1], [1]]
    assert _batches([], lambda n: n, 10, 3) == [[]]


def sp_items(api, ds_id):
    from supposing.cloud.models import ItemSummary

    return [ItemSummary.parse(i) for i in api.datasets[ds_id]["items"]]
