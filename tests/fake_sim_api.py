"""The simulation, population, image and chat routes of the fake API (fake_api.FakeAPI delegates ``/v1/simulations``,
``/v1/populations``, ``/v1/images`` and ``/v1/chats`` here). The engine runs only on the hosted API, so results come from data/sim.json: what the engine
made on the mock for one spec of each type (kept current by the private engine's tests). Money follows the API's rules
(billed at fake_api.PRICE a call unless the model is mock); a few refusals stand in for the API's checks."""
from __future__ import annotations

import copy
import json
import re
import uuid
from pathlib import Path
from typing import Any

import httpx

DATA = json.loads((Path(__file__).parent / "data" / "sim.json").read_text())
TYPES: list[str] = DATA["types"]
LIBRARY = {p["id"]: p for p in DATA["library"]}
NOW = "2026-12-03T10:00:00Z"


def _err(status: int, code: str, message: str, hint: str | None = None,
         details: list[dict[str, Any]] | None = None) -> httpx.Response:
    return httpx.Response(status, json={"code": code, "message": message, "hint": hint, "details": details})


def _invalid(code: str, message: str, field: str, hint: str | None = None) -> httpx.Response:
    return _err(422, "invalid_request", message, hint, [{"field": field, "message": "%s: %s" % (code, message)}])


def _model(value: Any, kind: str) -> dict[str, Any]:
    from supposing.cloud import LEVELS

    if isinstance(value, dict):
        return {"provider": value.get("provider", "openrouter"), "model": value.get("model"),
                "level": value.get("level")}
    v = value or DATA["results"][kind]["default_level"]
    if v in LEVELS:
        return {"provider": "openrouter", "model": LEVELS[v], "level": v}
    if v == "mock":
        return {"provider": "mock", "model": "mock", "level": None}
    return {"provider": "openrouter", "model": v, "level": None}


def _check(kind: str, spec: dict[str, Any]) -> httpx.Response | None:
    """The API's refusals the client tests rely on (the engine checks everything else there)."""
    if kind == "survey" and spec.get("options") is not None and len(spec["options"]) < 2:
        return _invalid("invalid_question", "A choice question needs 2 to 12 options.", "spec.options",
                        "Give at least two options, or none for an open question.")
    for n, q in enumerate(spec.get("questions") or [] if kind == "survey" else []):
        if q.get("options") is not None and len(q["options"]) < 2:
            return _invalid("invalid_question", "A choice question needs 2 to 12 options.",
                            "spec.questions[%d].options" % n, "Give at least two options, or none for an open question.")
    if kind == "variants" and len(spec.get("variants") or []) < 2:
        return _invalid("invalid_variants", "Variants compares 2 to 50 texts.", "spec.variants")
    return None


class FakeSim:
    def __init__(self, api: Any):
        self.api = api  # the FakeAPI: balance, price, polls
        self.populations: dict[str, dict[str, Any]] = {}
        self.simulations: dict[str, dict[str, Any]] = {}
        self.bodies: list[dict[str, Any]] = []  # every create and estimate body, in order
        self.images: dict[str, dict[str, Any]] = {}  # uploads, by id
        self.chats: dict[str, dict[str, Any]] = {}  # by id, each with its messages

    # --- images ----------------------------------------------------------------------------------------------------
    def images_route(self, m: str, parts: list[str], req: httpx.Request) -> httpx.Response:
        if m == "POST" and parts == ["images"]:
            ctype = req.headers.get("content-type", "")
            if not ctype.startswith("multipart/form-data") or b'name="file"' not in req.content:
                return _err(422, "invalid_request", "Upload the image as the multipart field file.")
            name = re.search(rb'filename="([^"]*)"', req.content)
            png = b"\x89PNG" in req.content
            iid = str(uuid.uuid5(uuid.NAMESPACE_OID, req.content.split(b"\r\n\r\n", 1)[-1].hex()))  # one per file
            self.images[iid] = {"id": iid, "media_type": "image/png" if png else "image/jpeg", "width": 1,
                                "height": 1, "bytes": len(req.content), "name": name.group(1).decode() if name else "",
                                "url": "http://fake/v1/public/images/%s?exp=1&sig=x" % iid, "created_at": NOW}
            return httpx.Response(201, json=self.images[iid])
        if m == "GET" and len(parts) == 2 and parts[1] in self.images:
            return httpx.Response(200, json=self.images[parts[1]])
        return _err(404, "image_not_found", "No image %s in this workspace." % parts[-1])

    def _image_refusal(self, node: Any, path: str = "spec") -> httpx.Response | None:
        """As the API: an image is shown by the id of its upload; inline data is refused."""
        items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()
        for k, v in items:
            where = "%s.%s" % (path, k) if isinstance(k, str) else "%s[%d]" % (path, k)
            if k == "images" and isinstance(v, list):
                for i, x in enumerate(v):
                    if isinstance(x, dict) and "data" in x:
                        return _invalid("invalid_request", "Images are uploaded first, then shown by id.",
                                        "%s[%d]" % (where, i), "Upload it with POST /v1/images.")
                    if (x.get("id") if isinstance(x, dict) else x) not in self.images:
                        return _err(422, "image_not_found", "No image %s in this workspace." % x)
            else:
                found = self._image_refusal(v, where)
                if found is not None:
                    return found
        return None

    # --- populations -----------------------------------------------------------------------------------------------
    @staticmethod
    def _pop(pid: str, body: dict[str, Any], lib: bool) -> dict[str, Any]:
        return {"id": pid, "name": body.get("name") or "", "description": body.get("description") or "",
                "source": body.get("source"), "size": body.get("size"), "n_segments": len(body.get("segments") or []),
                "n_personas": body.get("n_personas", len(body.get("personas") or [])), "library": lib,
                "validated": bool((body.get("source") or {}).get("validated")) if lib else None,
                "created_at": None if lib else NOW, "updated_at": None if lib else NOW,
                "segments": list(body.get("segments") or []), "personas": list(body.get("personas") or []),
                "track_record": None if lib else {"n": 0, "summary": None}}

    @staticmethod
    def _summary(p: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in p.items() if k not in ("segments", "personas", "track_record")}

    def _find_population(self, pid: str) -> dict[str, Any] | None:
        if pid in LIBRARY:
            return self._pop(pid, LIBRARY[pid], True)
        return self.populations.get(pid)

    def populations_route(self, m: str, parts: list[str], body: Any) -> httpx.Response:
        if parts == ["populations", "library"]:
            return httpx.Response(200, json={"data": [self._summary(self._pop(i, p, True)) for i, p in LIBRARY.items()],
                                             "next_cursor": None})
        if parts == ["populations"] and m == "POST":
            if not (body.get("segments") or body.get("description")):
                return _invalid("invalid_population", "A population needs a description or segments.", "population")
            pid = str(uuid.uuid4())
            self.populations[pid] = self._pop(pid, body, False)
            return httpx.Response(201, json=self.populations[pid])
        if parts == ["populations"]:
            return httpx.Response(200, json={"data": [self._summary(p) for p in reversed(list(self.populations.values()))],
                                             "next_cursor": None})
        if parts == ["populations", "import"] and m == "POST":
            by = body["by"][0]
            if any(by not in r for r in body["rows"]):
                return _invalid("invalid_population", "The table has no column %r." % by, "rows")
            values = list(dict.fromkeys(str(r[by]) for r in body["rows"]))
            segs = [{"id": v.lower(), "name": v, "weight": sum(1 for r in body["rows"] if str(r[by]) == v)}
                    for v in values]
            people = [{"id": "r%d" % (i + 1), "name": r.get("name") or "Person %d" % (i + 1), "segment": str(r[by]).lower(),
                       "description": "", "attributes": {k: v for k, v in r.items() if k != "name"}, "origin": "own"}
                      for i, r in enumerate(body["rows"])] if body.get("personas", True) else []
            pid = str(uuid.uuid4())
            self.populations[pid] = self._pop(pid, {"name": body["name"], "segments": segs, "personas": people,
                                                    "source": {"kind": "table"}}, False)
            return httpx.Response(201, json=self.populations[pid])
        pid = parts[1]
        found = self._find_population(pid)
        if found is None:
            return _err(404, "population_not_found", "Population not found.", "List populations to find its id.")
        if m in ("PATCH", "DELETE") and found["library"]:
            return _err(409, "population_read_only", "A starter population can't be changed or deleted.",
                        "Save a copy with POST /v1/populations.")
        if len(parts) >= 3 and parts[2] == "personas":
            return self._personas_route(m, found, parts[3] if len(parts) > 3 else None, body)
        if m == "DELETE":
            del self.populations[pid]
            return httpx.Response(204)
        if m == "PATCH":
            merged = {**{k: found[k] for k in ("name", "description", "segments", "personas", "source", "size")},
                      **{k: v for k, v in body.items() if v is not None}}
            self.populations[pid] = self._pop(pid, merged, False)
            return httpx.Response(200, json=self.populations[pid])
        return httpx.Response(200, json=found)


    def _personas_route(self, m: str, found: dict[str, Any], persona_id: str | None, body: Any) -> httpx.Response:
        people = list(found["personas"])
        if m == "POST":
            seg = (body or {}).get("segment_column")
            new = [{"origin": "own", **p} for p in body.get("personas") or []]
            new += [{"id": "r%d" % (len(people) + i + 1), "name": r.get("name") or "Person", "segment": str(r.get(seg, "")),
                     "attributes": r, "origin": "own"} for i, r in enumerate(body.get("rows") or [])]
            for i, p in enumerate(new):
                p.setdefault("id", "p%d" % (len(people) + i + 1))
            people += new
        else:
            at = next((i for i, p in enumerate(people) if p["id"] == persona_id), None)
            if at is None:
                return _err(404, "persona_not_found", "Persona not found.", "List the personas to find its id.")
            if m == "DELETE":
                del people[at]
                found["personas"], found["n_personas"] = people, len(people)
                return httpx.Response(204)
            people[at] = {**people[at], **body}
        found["personas"], found["n_personas"] = people, len(people)
        return httpx.Response(200, json=found)

    # --- chats -----------------------------------------------------------------------------------------------------
    def _chat_population(self, body: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None, httpx.Response | None]:
        pid, inline = body.get("population_id"), body.get("population")
        if (pid is None) == (inline is None):
            return None, None, _invalid("invalid_request", "Send population_id or population: who the chat is with.",
                                        "population_id")
        if pid is not None:
            found = self._find_population(pid)
            if found is None:
                return None, None, _err(404, "population_not_found", "Population not found.",
                                        "List populations to find its id.")
            return found, pid, None
        return dict(inline), None, None

    def _chat_price(self, model: dict[str, Any], pop: dict[str, Any]) -> tuple[int, bool, float]:
        calls = max(1, len(pop.get("segments") or []))
        billed = model["provider"] != "mock"
        return calls, billed, round(calls * self.api.price, 6) if billed else 0.0

    def _chat_view(self, c: dict[str, Any], full: bool = True) -> dict[str, Any]:
        out = {"id": c["id"], "title": c["title"] or "New chat", "population_id": c["population_id"],
               "population_name": c["population"].get("name") or None, "model": c["model"],
               "model_name": c["model"]["model"], "message_count": len(c["messages"]), "created_at": NOW,
               "updated_at": NOW}
        if full:
            segs = c["population"].get("segments") or []
            out.update(people=4, messages=[self._message_view(x) for x in c["messages"]],
                       segments=[{"id": s.get("id") or "s%d" % n, "name": s["name"], "weight": round(1 / len(segs), 4)}
                                 for n, s in enumerate(segs, 1)] if len(segs) > 1 else [])
        return out

    @staticmethod
    def _message_view(x: dict[str, Any]) -> dict[str, Any]:
        done = x["status"] == "done"
        res = x["result"]
        segments = [{"id": s["id"], "name": s["name"], "weight": s["weight"], "status": s["status"] if done else
                     "pending", "who": s["reply"]["who"] if done else None, "says": s["reply"]["says"] if done else None,
                     "lean": {"label": s["lean"]["label"], "share": s["lean"]["share"]} if done and s["lean"] else None,
                     "people": [{"who": p["who"], "says": p["says"], "stance": p["stance"]} for p in s["people"]]
                     if done else [], "call_key": s["call"]} for s in res["segments"]]
        return {"id": x["id"], "chat_id": x["chat_id"], "seq": x["seq"], "text": x["text"], "status": x["status"],
                "simulation_id": x["simulation_id"], "yes_no": bool(res["yes_no"]) and done, "segments": segments,
                "all": {"label": res["all"]["label"], "share": res["all"]["share"]} if done and res["all"] else None,
                "summary": res["summary"] if done else None,
                "cost_usd": {"held": 0.0 if done else x["held"], "spent": x["spent"] if done else 0.0},
                "error": None, "created_at": NOW}

    @staticmethod
    def _chat_result(pop: dict[str, Any], text: str) -> dict[str, Any]:
        """The engine's chat result on the mock (data/sim.json), with this chat's segments and message."""
        made = copy.deepcopy(DATA["results"]["chat"]["result"])
        segs = pop.get("segments") or [{"name": pop.get("name") or "Everyone"}]
        template = made["segments"]
        made["segments"] = [{**template[n % len(template)], "id": s.get("id") or "s%d" % (n + 1), "name": s["name"],
                             "weight": round(1 / len(segs), 4), "call": "seg/%s" % (s.get("id") or "s%d" % (n + 1))}
                            for n, s in enumerate(segs)]
        made["message"] = text
        return made

    def chats_route(self, m: str, parts: list[str], body: Any, req: httpx.Request) -> httpx.Response:
        if parts == ["chats", "estimate"] and m == "POST":
            self.bodies.append(copy.deepcopy(body))
            if body.get("chat_id"):
                c = self.chats.get(body["chat_id"])
                if c is None:
                    return _err(404, "chat_not_found", "Chat not found.", "List chats to find its id.")
                pop, model = c["population"], c["model"]
                busy = any(x["status"] in ("queued", "running") for x in c["messages"])
            else:
                pop, _, refusal = self._chat_population(body)
                if refusal is not None:
                    return refusal
                assert pop is not None
                model, busy = _model(body.get("model"), "chat"), False
            calls, billed, most = self._chat_price(model, pop)
            blockers = []
            if busy:
                blockers.append({"code": "chat_busy", "message": "The last message is still being answered.",
                                 "hint": "Wait for its replies, then send this one."})
            if billed and most > self.api.balance + 1e-9:
                blockers.append({"code": "insufficient_credit", "message": "This message holds at most $%.2f of credit "
                                 "and the balance is $%.2f." % (most, self.api.balance), "hint": "Add credit."})
            return httpx.Response(200, json={"cost_usd": {"expected": round(most / 2, 6), "max": most}, "calls": calls,
                                             "model": model, "population_name": pop.get("name") or "",
                                             "billed": billed, "balance_usd": self.api.balance if billed else None,
                                             "seconds": 5, "can_send": not blockers, "blockers": blockers})
        if parts == ["chats"] and m == "POST":
            self.bodies.append(copy.deepcopy(body))
            pop, pid, refusal = self._chat_population(body)
            if refusal is not None:
                return refusal
            assert pop is not None
            cid = str(uuid.uuid4())
            self.chats[cid] = {"id": cid, "title": (body.get("title") or "").strip(), "population_id": pid,
                               "population": {k: pop.get(k) for k in ("name", "description", "segments")},
                               "model": _model(body.get("model"), "chat"), "messages": []}
            return httpx.Response(201, json=self._chat_view(self.chats[cid]))
        if parts == ["chats"]:
            rows = list(reversed(list(self.chats.values())))
            return httpx.Response(200, json={"data": [self._chat_view(c, full=False) for c in rows],
                                             "next_cursor": None})
        c = self.chats.get(parts[1])
        if c is None:
            return _err(404, "chat_not_found", "Chat not found.", "List chats to find its id.")
        if len(parts) == 2 and m == "DELETE":
            del self.chats[parts[1]]
            return httpx.Response(204)
        if len(parts) == 2:
            return httpx.Response(200, json=self._chat_view(c))
        if parts[2:] == ["messages"] and m == "POST":
            self.bodies.append(copy.deepcopy(body))
            if any(x["status"] in ("queued", "running") for x in c["messages"]):
                return _err(409, "chat_busy", "The last message is still being answered.",
                            "Wait for its replies, then send this one.")
            calls, billed, most = self._chat_price(c["model"], c["population"])
            if billed and most > self.api.balance + 1e-9:
                return _err(402, "insufficient_credit", "This message holds at most $%.2f of credit and the balance "
                            "is $%.2f." % (most, self.api.balance), "Add credit.")
            sid = str(uuid.uuid4())  # the simulation that answers it, with the engine's calls as its evidence
            text = str(body.get("text") or "").strip()
            result = self._chat_result(c["population"], text)
            self.simulations[sid] = {
                "id": sid, "type": "chat", "name": c["title"] or text, "status": "done", "spec": {"type": "chat"},
                "population_id": c["population_id"], "model": c["model"], "billed": billed,
                "source": req.headers.get("supposing-source") or "api", "max_cost_usd": None, "max_calls": calls,
                "held": most, "planned": calls, "spent": most, "calls": copy.deepcopy(DATA["results"]["chat"]["calls"]),
                "result": result, "polls": 0}
            msg = {"id": str(uuid.uuid4()), "chat_id": c["id"], "seq": len(c["messages"]) + 1, "text": text,
                   "status": "queued", "simulation_id": sid, "result": result, "held": most, "spent": most, "polls": 0}
            c["messages"].append(msg)
            c["title"] = c["title"] or text[:80]
            return httpx.Response(201, json=self._message_view(msg))
        if len(parts) == 4 and parts[2] == "messages":
            msg = next((x for x in c["messages"] if x["id"] == parts[3]), None)
            if msg is None:
                return _err(404, "chat_message_not_found", "Message not found.")
            msg["polls"] += 1
            if msg["status"] in ("queued", "running"):
                msg["status"] = "done" if msg["polls"] >= self.api.polls_until_done else "running"
            return httpx.Response(200, json=self._message_view(msg))
        return _err(404, "not_found", "No route.")

    # --- simulations -----------------------------------------------------------------------------------------------
    def _resolve(self, body: dict[str, Any]) -> tuple[dict[str, Any] | None, httpx.Response | None, str | None]:
        spec = dict(body.get("spec") or {})
        pid = body.get("population_id")
        if pid and body.get("population") is not None:
            return None, _err(422, "invalid_request", "Send population_id or population, not both."), None
        if body["type"] not in TYPES:
            return None, _err(422, "invalid_request", "No simulation type %s." % body["type"],
                              "Use one of: %s." % ", ".join(TYPES),
                              [{"field": "type", "message": "one of %s" % ", ".join(TYPES)}]), None
        if pid:
            found = self._find_population(pid)
            if found is None:
                return None, _err(404, "population_not_found", "Population not found.",
                                  "List them: supposing populations list"), None
            spec["population"] = {k: found[k] for k in ("name", "description", "segments", "personas", "source",
                                                         "size")}
        elif body.get("population") is not None:
            spec["population"] = body["population"]
        refusal = self._image_refusal(body.get("spec") or {}) or _check(body["type"], spec)
        return ({**spec, "type": body["type"]}, None, pid) if refusal is None else (None, refusal, None)

    @staticmethod
    def _made(spec: dict[str, Any]) -> dict[str, Any]:
        """What the engine makes of a spec on the mock (sim.json). A survey of one question has its own fixture: the
        same calls and the same result."""
        one = spec["type"] == "survey" and (spec.get("question") or len(spec.get("questions") or []) == 1)
        return DATA["results"]["one_question" if one else spec["type"]]

    def _estimate(self, body: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
        model = _model(body.get("model"), spec["type"])
        calls = self._made(spec)["planned"]
        billed = model["provider"] != "mock"
        price = self.api.price
        most = round(calls * price, 6) if billed else 0.0
        cap = body.get("max_cost_usd")
        held = min(most, cap) if cap is not None else most
        blockers = []
        if billed and held > self.api.balance + 1e-9:
            blockers.append({"code": "insufficient_credit", "message": "This simulation holds at most $%.2f of credit "
                             "while it runs, and the balance is $%.2f." % (held, self.api.balance),
                             "hint": "Add credit."})
        if billed and cap is not None and cap < price:
            blockers.append({"code": "cost_cap_too_low", "message": "Its first calls can cost up to $%.4f, more than "
                             "max_cost_usd ($%.4f)." % (price, cap), "hint": "Raise max_cost_usd."})
        return {"type": spec["type"], "model": model, "default_level": DATA["results"][spec["type"]]["default_level"],
                "calls": calls, "tokens": {"input": 400 * calls, "output": 120 * calls},
                "cost_usd": {"expected": round(most / 2, 6) if billed else 0.0, "max": held},
                "by_level": [{"level": "quick", "model": "anthropic/claude-haiku-5.5", "max_usd": round(calls * price, 6),
                              "expected_usd": round(calls * price / 2, 6)}] if billed else [],
                "billed": billed, "held_usd": held if billed else None,
                "balance_usd": self.api.balance if billed else None,
                "balance_after_usd": round(self.api.balance - held, 6) if billed else None,
                "prices": {"usd_per_mtok_input": 0.13, "usd_per_mtok_output": 0.65, "fixed": True} if billed else None,
                "seconds": 5 + calls // 4, "data_policy": "standard", "zdr_available": True,
                "can_start": not blockers, "blockers": blockers}

    def _view(self, s: dict[str, Any], full: bool = True) -> dict[str, Any]:
        done = s["status"] == "done"
        n = s["planned"]
        out = {"id": s["id"], "type": s["type"], "name": s["name"], "status": s["status"],
               "summary": (s["result"] or {}).get("summary") if done else None,
               "population_id": s["population_id"], "population_name": (s["spec"].get("population") or {}).get("name"),
               "model": s["model"], "model_name": s["model"]["model"], "billed": s["billed"], "source": s["source"],
               "max_cost_usd": s["max_cost_usd"],
               "calls": {"planned": n, "done": n if done else n // 2, "failed": 0, "max": s["max_calls"]},
               "cost_usd": {"held": 0.0 if s["status"] in ("done", "failed", "canceled") else s["held"],
                            "spent": s["spent"] if done else 0.0},
               "stopped_by": None, "error": s.get("error"), "status_message": None, "created_at": NOW,
               "started_at": NOW, "finished_at": NOW if s["status"] in ("done", "failed", "canceled") else None}
        if full:
            out.update(spec=s["spec"], result=s["result"] if done else None, result_calls=n if done else 0,
                       outcome=s.get("outcome"), score=None, data_policy="standard", prices=None)
        return out

    def simulations_route(self, m: str, parts: list[str], body: Any, req: httpx.Request) -> httpx.Response:
        if parts == ["simulations", "types"]:
            return httpx.Response(200, json={"data": TYPES})
        if parts in (["simulations", "estimate"], ["simulations"]) and m == "POST":
            self.bodies.append(copy.deepcopy(body))
            spec, refusal, pid = self._resolve(body)
            if refusal is not None:
                return refusal
            assert spec is not None
            est = self._estimate(body, spec)
            if parts[-1] == "estimate":
                return httpx.Response(200, json=est)
            if est["blockers"]:
                b = est["blockers"][0]
                return _err(402 if b["code"] == "insufficient_credit" else 400, b["code"], b["message"], b["hint"])
            made = self._made(spec)
            sid = str(uuid.uuid4())
            self.simulations[sid] = {
                "id": sid, "type": spec["type"], "name": body.get("name") or "%s · %s" % (
                    spec["type"], (spec.get("population") or {}).get("name") or "general public"),
                "status": "queued", "spec": spec, "population_id": pid, "model": est["model"],
                "billed": est["billed"], "source": req.headers.get("supposing-source") or "api",
                "max_cost_usd": body.get("max_cost_usd"), "max_calls": est["calls"], "held": est["cost_usd"]["max"],
                "planned": made["planned"], "spent": round(made["planned"] * self.api.price, 6) if est["billed"] else 0.0,
                "calls": copy.deepcopy(made["calls"]), "result": copy.deepcopy(made["result"]), "polls": 0}
            return httpx.Response(201, json=self._view(self.simulations[sid]))
        if parts == ["simulations"]:
            rows = list(reversed(list(self.simulations.values())))
            q = req.url.params
            rows = [s for s in rows if (s["type"] == q["type"] if q.get("type") else s["type"] != "chat")
                    and (not q.get("status") or s["status"] == q["status"])]
            return httpx.Response(200, json={"data": [self._view(s, full=False) for s in rows], "next_cursor": None})
        s = self.simulations.get(parts[1])
        if s is None:
            return _err(404, "simulation_not_found", "Simulation not found.", "List simulations to find its id.")
        if len(parts) == 2 and m == "DELETE":
            del self.simulations[parts[1]]
            return httpx.Response(204)
        if len(parts) == 2:
            s["polls"] += 1
            if s["status"] in ("queued", "running"):
                s["status"] = "done" if s["polls"] >= self.api.polls_until_done else "running"
            return httpx.Response(200, json=self._view(s))
        if parts[2] == "cancel":
            if s["status"] in ("queued", "running"):
                s["status"] = "canceled"
            return httpx.Response(200, json=self._view(s))
        if parts[2] == "calls":
            q = req.url.params
            rows = [{"id": str(i), "stage": 1, "attempts": 1, "replies": 1, "cost_usd": None, "latency_ms": None,
                     "finished_at": NOW, "meta": None, **c} for i, c in enumerate(s["calls"])
                    if not (q.get("kind") and c["kind"] != q["kind"]
                            or q.get("key_prefix") and not c["key"].startswith(q["key_prefix"]))]
            start, limit = int(q.get("cursor") or 0), int(q.get("limit") or 50)
            more = start + limit < len(rows)
            return httpx.Response(200, json={"data": rows[start:start + limit],
                                             "next_cursor": str(start + limit) if more else None})
        if parts[2] in ("anchors", "outcome"):
            if s["status"] != "done":
                return _err(409, "simulation_not_done", "Anchors and outcomes apply to a finished simulation.")
            if parts[2] == "outcome":
                s["outcome"] = body["outcome"]
            else:  # the API reads the stored replies again with the anchors; here the spec records them
                s["spec"] = {**s["spec"], "anchor" if s["type"] == "experiment" else "anchors": body["anchors"]}
            return httpx.Response(200, json=self._view(s))
        return _err(404, "not_found", "No route.")
