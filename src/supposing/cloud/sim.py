"""Simulations and populations on the hosted API (``/v1/simulations``, ``/v1/populations``).

The simulation engine runs on the Supposing API's workers, paid from the workspace's credit (or its own model key);
this module only sends specs and reads results. A spec is a JSON object with a ``type`` (ask, survey, variants,
reactions, experiment, market or population) and that type's fields, as the HTTP API takes it. An image in it, given
inline as ``{"media_type", "data"}`` (base64), is uploaded first (``images.upload``) and sent as ``{"id": ...}``.

    from supposing.cloud import Client
    with Client() as sp:
        spec = {"type": "survey", "population": "library:online-shoppers",
                "question": "Would you pay $9 a month for this?", "options": ["Yes", "No"]}
        print(sp.simulations.estimate(spec).describe())          # calls and money, before anything is spent
        sim = sp.simulations.run(spec, max_cost_usd=0.50)        # create, wait, read
        print(sim.summary)
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import os
import re
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .errors import CloudError
from .models import FINISHED, Page, Prices, RunFailure, _dt, _Model

if TYPE_CHECKING:  # the client imports this module; these names are only for type checking here
    from .client import AsyncClient, Client, _Call

LIBRARY_PREFIX = "library:"  # a starter population's id, as the API names it
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)
SIM_FINISHED = FINISHED  # done | failed | canceled
PAGE_MAX = 200  # the most rows the API sends in one page of a list


def money_text(usd: float) -> str:
    from ..present import _money

    return _money(usd)


# --- models ------------------------------------------------------------------------------------------------------
@dataclass
class StoredPopulation(_Model):
    """A population as the API holds it. ``id`` is a uuid for the workspace's own, ``library:<slug>`` for a starter
    population (read-only, shared by everyone). A list leaves ``segments`` and ``personas`` empty; ``get`` fills them."""

    id: str
    name: str
    description: str
    source: dict[str, Any] | None
    size: int | None
    n_segments: int
    n_personas: int
    library: bool
    validated: bool | None
    segments: list[dict[str, Any]] = field(default_factory=list)
    personas: list[dict[str, Any]] = field(default_factory=list)
    track_record: dict[str, Any] | None = None
    created_at: datetime | None = None

    @classmethod
    def parse(cls, d: dict[str, Any]) -> StoredPopulation:
        return cls(d, str(d.get("id")), d.get("name") or "", d.get("description") or "", d.get("source"),
                   d.get("size"), int(d.get("n_segments") or 0), int(d.get("n_personas") or 0), bool(d.get("library")),
                   d.get("validated"), list(d.get("segments") or []), list(d.get("personas") or []),
                   d.get("track_record"), _dt(d.get("created_at")))

    def body(self) -> dict[str, Any]:
        """The population as a simulation copies it in: name, description, segments, personas, source, size."""
        out: dict[str, Any] = {"name": self.name, "description": self.description, "segments": self.segments,
                               "personas": self.personas, "source": self.source or {"kind": "described"},
                               "size": self.size}
        if isinstance(self.track_record, Mapping) and self.track_record.get("summary"):
            out["track_record"] = self.track_record["summary"]
        return out


@dataclass
class UploadedImage(_Model):
    """An image uploaded for simulations: an ad, a screenshot, a package. A material shows it as ``{"id": id}``. It
    is stored upright, without its metadata, at most 1568 pixels a side; ``url`` loads it with no sign-in for an hour
    or more."""

    id: str
    media_type: str
    width: int
    height: int
    bytes: int
    name: str
    url: str
    created_at: datetime | None = None

    @classmethod
    def parse(cls, d: dict[str, Any]) -> UploadedImage:
        return cls(d, str(d.get("id")), d.get("media_type") or "", int(d.get("width") or 0), int(d.get("height") or 0),
                   int(d.get("bytes") or 0), d.get("name") or "", d.get("url") or "", _dt(d.get("created_at")))


IMAGE_SUFFIX = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "image/gif": ".gif"}


def image_file(image: Any, name: str | None = None) -> tuple[str, bytes]:
    """(file name, bytes) of an image to upload: a file path, the bytes, or ``{"media_type", "data"}`` with the data
    in base64 (as a material holds an image)."""
    if isinstance(image, (bytes, bytearray)):
        return name or "image", bytes(image)
    if isinstance(image, (str, os.PathLike)):
        path = Path(image)
        try:
            return name or path.name, path.read_bytes()
        except OSError as e:
            raise CloudError("Could not read the image %s (%s)." % (path, e.strerror or type(e).__name__),
                             code="invalid_image", hint="Give the path of a PNG, JPEG, WebP or GIF file.") from None
    if isinstance(image, Mapping) and isinstance(image.get("data"), str):
        try:
            data = base64.b64decode(image["data"], validate=True)
        except (binascii.Error, ValueError):
            raise CloudError("An image's data is not base64.", code="invalid_image",
                             hint="Give the image as a file path, or its bytes, instead.") from None
        return name or str(image.get("name") or "image" + IMAGE_SUFFIX.get(str(image.get("media_type")), "")), data
    raise CloudError("An image is a file path, its bytes, or {\"media_type\", \"data\"} with the data in base64.",
                     code="invalid_image", hint="Upload a PNG, JPEG, WebP or GIF file.")


def inline_images(node: Any) -> list[Mapping[str, Any]]:
    """The images a spec gives inline, with their data, in its ``images`` lists: the API shows an image only by the
    id of its upload, so these are uploaded before the spec is sent."""
    if isinstance(node, Mapping):
        out: list[Mapping[str, Any]] = []
        for k, v in node.items():
            if k == "images" and isinstance(v, list):
                out += [x for x in v if isinstance(x, Mapping) and "data" in x]
            else:
                out += inline_images(v)
        return out
    if isinstance(node, list):
        return [x for v in node for x in inline_images(v)]
    return []


def image_key(image: Mapping[str, Any]) -> str:
    """An inline image's identity, so one client uploads the same image once (an estimate, then the simulation)."""
    return hashlib.sha256(("%s\n%s" % (image.get("media_type"), image.get("data"))).encode()).hexdigest()


def with_image_ids(node: Any, ids: Mapping[int, str]) -> Any:
    """A copy of the spec with each inline image (keyed by ``id()``) replaced by ``{"id": <its upload>}``."""
    if isinstance(node, Mapping):
        return {k: [{"id": ids[id(x)]} if id(x) in ids else x for x in v]
                if k == "images" and isinstance(v, list) else with_image_ids(v, ids) for k, v in node.items()}
    if isinstance(node, list):
        return [with_image_ids(v, ids) for v in node]
    return node


@dataclass
class LevelCost:
    """The same simulation on one model level's default model: what starting it would hold."""
    level: str
    model: str
    max_usd: float | None
    expected_usd: float | None


@dataclass
class SimulationEstimate(_Model):
    """What a simulation would cost before it starts, and whether it can: calls (every stage included), tokens,
    money (about ``cost_usd["expected"]``, at most ``cost_usd["max"]``), rough seconds, and the blockers
    ``create`` would refuse with. ``by_level`` prices the same simulation at each model level."""

    type: str
    model: dict[str, Any]
    calls: int
    tokens: dict[str, int]
    cost_usd: dict[str, float | None]
    billed: bool
    held_usd: float | None
    balance_usd: float | None
    balance_after_usd: float | None
    prices: Prices | None
    seconds: int | None
    can_start: bool
    blockers: list[dict[str, Any]]
    by_level: list[LevelCost] = field(default_factory=list)

    @classmethod
    def parse(cls, d: dict[str, Any]) -> SimulationEstimate:
        levels = [LevelCost(str(x.get("level")), str(x.get("model")), x.get("max_usd"), x.get("expected_usd"))
                  for x in d.get("by_level") or []]
        return cls(d, d.get("type") or "", dict(d.get("model") or {}), int(d.get("calls") or 0),
                   dict(d.get("tokens") or {}), dict(d.get("cost_usd") or {}), bool(d.get("billed")),
                   d.get("held_usd"), d.get("balance_usd"), d.get("balance_after_usd"), Prices.parse(d.get("prices")),
                   d.get("seconds"), bool(d.get("can_start", True)), list(d.get("blockers") or []), levels)

    @property
    def max_usd(self) -> float | None:
        return self.cost_usd.get("max")

    def describe(self) -> str:
        """One line for a person: calls, about what it costs and the most it can, and time."""
        return estimate_line(self.raw)


def estimate_line(est: Mapping[str, Any]) -> str:
    """Calls, money and time in one line, from the API's SimulationEstimate (or the CLI's local estimate in the same
    shape): "about $X" is what it is expected to cost, "at most $Y" the most it can (on credit, what starting
    holds). A local estimate names what the cost rests on (``cost_basis``)."""
    calls = int(est.get("calls") or 0)
    money = est.get("cost_usd") or {}
    top, about = money.get("max"), money.get("expected")
    if est.get("cost_basis") and not top:
        cost = str(est["cost_basis"])
    elif top is None:
        cost = "cost unknown for this model"
    elif est.get("billed"):
        held = est.get("held_usd")
        cost = "about %s, at most %s held from credit" % (money_text(about if about is not None else top),
                                                           money_text(held if held is not None else top))
    elif top == 0:
        cost = "free"
    elif about is not None:
        cost = "about %s, at most %s" % (money_text(about), money_text(top))
    else:
        cost = "at most %s" % money_text(top)
    line = "%d model call%s, %s" % (calls, "" if calls == 1 else "s", cost)
    if est.get("seconds"):
        from ..present import _duration

        line += ", about %s" % _duration(float(est["seconds"]))
    return line


@dataclass
class SimulationCalls:
    """Calls by state. ``planned`` grows as a staged simulation plans each stage; ``max`` is the estimate's bound."""
    planned: int
    done: int
    failed: int
    max: int

    @classmethod
    def parse(cls, d: Any) -> SimulationCalls:
        d = d if isinstance(d, Mapping) else {}
        return cls(*(int(d.get(k) or 0) for k in ("planned", "done", "failed", "max")))


@dataclass
class Simulation(_Model):
    """A simulation: its status, calls and money, and (from ``get``) its spec and result, partial while it runs.
    ``summary`` is the result's one sentence; ``cautions`` travel with every number; ``result`` holds the numbers
    (the type's own shape: ``questions``, ``segments``, ``ranking``, ``scenarios``, ...)."""

    id: str
    type: str
    name: str
    status: str  # queued | running | done | failed | canceled
    summary: str | None
    population_id: str | None
    population_name: str | None
    model: dict[str, Any]
    billed: bool
    max_cost_usd: float | None
    calls: SimulationCalls
    spent_usd: float  # what its calls cost (cost_usd.spent): on credit, the credit charged
    held_usd: float  # on credit: still held and not yet spent (cost_usd.held; 0 once it ends)
    stopped_by: str | None  # budget: its hold or max_cost_usd covered no more calls, so it stopped with what it had
    error: RunFailure | None
    status_message: str | None
    created_at: datetime | None
    finished_at: datetime | None
    spec: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    outcome: dict[str, Any] | None = None
    score: dict[str, Any] | None = None

    @property
    def finished(self) -> bool:
        return self.status in SIM_FINISHED

    @property
    def cautions(self) -> list[dict[str, Any]]:
        return list((self.result or {}).get("cautions") or [])

    @classmethod
    def parse(cls, d: dict[str, Any]) -> Simulation:
        money: Mapping[str, Any] = d["cost_usd"] if isinstance(d.get("cost_usd"), Mapping) else {}
        return cls(d, str(d.get("id")), d.get("type") or "", d.get("name") or "", d.get("status") or "",
                   d.get("summary"), d.get("population_id"), d.get("population_name"), dict(d.get("model") or {}),
                   bool(d.get("billed")), d.get("max_cost_usd"), SimulationCalls.parse(d.get("calls")),
                   float(money.get("spent") or 0), float(money.get("held") or 0), d.get("stopped_by"),
                   RunFailure.parse(d["error"]) if isinstance(d.get("error"), Mapping) else None,
                   d.get("status_message"), _dt(d.get("created_at")), _dt(d.get("finished_at")),
                   dict(d.get("spec") or {}), d.get("result"), d.get("outcome"), d.get("score"))


@dataclass
class SimulationCall(_Model):
    """One model call and what came back: the evidence behind every number."""
    id: str
    key: str
    kind: str
    stage: int
    status: str
    system: str
    user: str
    reply: str | None
    parsed: dict[str, Any] | None
    error: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    cost_usd: float | None
    latency_ms: int | None

    @classmethod
    def parse(cls, d: dict[str, Any]) -> SimulationCall:
        return cls(d, str(d.get("id")), str(d.get("key") or ""), str(d.get("kind") or ""), int(d.get("stage") or 0),
                   str(d.get("status") or ""), d.get("system") or "", d.get("user") or "", d.get("reply"),
                   d.get("parsed"), d.get("error"), d.get("prompt_tokens"), d.get("completion_tokens"),
                   d.get("cost_usd"), d.get("latency_ms"))


# --- chats ----------------------------------------------------------------------------------------------------------
@dataclass
class ChatPerson:
    """One person's reply to a message. The same people answer every message of a chat."""
    who: str
    says: str
    stance: str | None  # yes | no | unsure on a yes/no message; None otherwise


@dataclass
class ChatLean:
    """Where a group stands on a yes/no message, from a handful of people: a lean to draw as a bar, not a figure to
    quote. ``label`` is yes, no, split or unsure; ``share`` is the share leaning yes, 0 to 1."""
    label: str
    share: float

    @classmethod
    def parse(cls, d: Any) -> ChatLean | None:
        return cls(str(d.get("label") or ""), float(d.get("share") or 0)) if isinstance(d, Mapping) else None


@dataclass
class ChatReply:
    """A segment's replies to a message: the leading one (``who``, ``says``: the person nearest the segment's lean),
    the lean on a yes/no message, and everyone who answered. ``call_key`` names the model call behind it
    (``simulations.calls(message.simulation_id, key_prefix=call_key)``)."""
    id: str
    name: str
    weight: float
    status: str
    who: str | None
    says: str | None
    lean: ChatLean | None
    people: list[ChatPerson]
    call_key: str

    @classmethod
    def parse(cls, d: Mapping[str, Any]) -> ChatReply:
        people = [ChatPerson(str(p.get("who") or ""), str(p.get("says") or ""), p.get("stance"))
                  for p in d.get("people") or []]
        return cls(str(d.get("id") or ""), str(d.get("name") or ""), float(d.get("weight") or 0),
                   str(d.get("status") or ""), d.get("who"), d.get("says"), ChatLean.parse(d.get("lean")), people,
                   str(d.get("call_key") or ""))


@dataclass
class ChatMessage(_Model):
    """A message and the population's replies, a segment at a time while it runs. On a yes/no message (``yes_no``)
    each segment has a lean, and ``everyone`` is the whole population's (the API's ``all``): the baseline each
    segment's lean is read beside. ``simulation_id`` is the simulation that answered it: its calls are the
    evidence."""
    id: str
    chat_id: str
    seq: int
    text: str
    status: str  # queued | running | done | failed | canceled
    simulation_id: str | None
    yes_no: bool
    segments: list[ChatReply]
    everyone: ChatLean | None
    summary: str | None
    spent_usd: float
    held_usd: float
    error: RunFailure | None
    created_at: datetime | None

    @property
    def finished(self) -> bool:
        return self.status in SIM_FINISHED

    @classmethod
    def parse(cls, d: dict[str, Any]) -> ChatMessage:
        money: Mapping[str, Any] = d["cost_usd"] if isinstance(d.get("cost_usd"), Mapping) else {}
        return cls(d, str(d.get("id")), str(d.get("chat_id") or ""), int(d.get("seq") or 0), str(d.get("text") or ""),
                   str(d.get("status") or ""), d.get("simulation_id"), bool(d.get("yes_no")),
                   [ChatReply.parse(x) for x in d.get("segments") or []], ChatLean.parse(d.get("all")),
                   d.get("summary"), float(money.get("spent") or 0), float(money.get("held") or 0),
                   RunFailure.parse(d["error"]) if isinstance(d.get("error"), Mapping) else None,
                   _dt(d.get("created_at")))


@dataclass
class Chat(_Model):
    """A chat with a population: the population (copied when the chat started, so later edits never change it), the
    model, and (from ``get``) its segments and every message with its replies."""
    id: str
    title: str
    population_id: str | None
    population_name: str | None
    model: dict[str, Any]
    model_name: str
    message_count: int
    created_at: datetime | None
    updated_at: datetime | None
    segments: list[dict[str, Any]] = field(default_factory=list)
    people: int = 0  # how many people answer in each segment
    messages: list[ChatMessage] = field(default_factory=list)

    @classmethod
    def parse(cls, d: dict[str, Any]) -> Chat:
        return cls(d, str(d.get("id")), str(d.get("title") or ""), d.get("population_id"), d.get("population_name"),
                   dict(d.get("model") or {}), str(d.get("model_name") or ""), int(d.get("message_count") or 0),
                   _dt(d.get("created_at")), _dt(d.get("updated_at")), list(d.get("segments") or []),
                   int(d.get("people") or 0), [ChatMessage.parse(m) for m in d.get("messages") or []])


@dataclass
class ChatEstimate(_Model):
    """What the next message would cost: one call a segment, about ``cost_usd["expected"]`` and at most
    ``cost_usd["max"]`` (what sending holds from credit; what it does not spend comes back), and whether it can be
    sent (``blockers`` says why not)."""
    calls: int
    cost_usd: dict[str, float | None]
    billed: bool
    balance_usd: float | None
    seconds: int | None
    can_send: bool
    blockers: list[dict[str, Any]]

    @classmethod
    def parse(cls, d: dict[str, Any]) -> ChatEstimate:
        return cls(d, int(d.get("calls") or 0), dict(d.get("cost_usd") or {}), bool(d.get("billed")),
                   d.get("balance_usd"), d.get("seconds"), bool(d.get("can_send", True)),
                   list(d.get("blockers") or []))

    @property
    def max_usd(self) -> float | None:
        return self.cost_usd.get("max")

    def describe(self) -> str:
        """One line for a person: calls, about what it costs and the most it can, and time."""
        return estimate_line(self.raw)


# --- request bodies ----------------------------------------------------------------------------------------------
def population_ref(value: Any) -> tuple[str | None, dict[str, Any] | None]:
    """``(population_id, population)`` for what a caller passes: an id (a workspace population's uuid, or
    ``library:<slug>``), a population dict, a ``StoredPopulation``, or a one-line description."""
    if value is None:
        return None, None
    if isinstance(value, StoredPopulation):
        return value.id, None
    if isinstance(value, str):
        ref = value.strip()
        if ref.startswith(LIBRARY_PREFIX) or UUID_RE.match(ref):
            return ref, None
        return None, described(ref)
    if isinstance(value, Mapping):
        return None, dict(value)
    raise CloudError("A population is an id, a population dict or a one-line description; got %s."
                     % type(value).__name__, code="invalid_population",
                     hint="For example \"library:online-shoppers\", or \"US adults who cook at home\".")


def described(description: str, segments: Mapping[str, str | Mapping[str, Any]] | None = None, *, name: str = "",
              size: int | None = None) -> dict[str, Any]:
    """A population typed in words: a one-line ``description`` and, optionally, ``segments`` as
    ``{name: description}``, or ``{name: {"description": ..., "weight": 2}}`` for a segment that counts more than
    the others (weights are relative; 1 when left out). The API checks it and fills in the rest."""
    segs = [{"name": k, **(dict(v) if isinstance(v, Mapping) else {"description": v})}
            for k, v in (segments or {}).items()]
    out: dict[str, Any] = {"name": name, "description": description, "segments": segs,
                           "source": {"kind": "described"}}
    if size is not None:
        out["size"] = size
    return out


def api_model(model: Any) -> Any:
    """What a simulation request sends as ``model``: a level, an OpenRouter id, mock, or ``{provider, model}`` for
    ``"provider:model"``. None leaves the API's default (the type's level)."""
    if model is None or isinstance(model, Mapping):
        return dict(model) if isinstance(model, Mapping) else None
    name = str(model).strip()
    kind, sep, chosen = name.partition(":")
    if sep and "/" not in kind and kind in ("openrouter", "mock", "claude_cli", "anthropic", "openai_compat"):
        return {"provider": kind, "model": chosen}
    return name


def simulation_body(spec: Mapping[str, Any], *, type: str | None = None, population: Any = None,
                    model: Any = None, name: str | None = None, max_cost_usd: float | None = None) -> dict[str, Any]:
    """The JSON body of ``POST /v1/simulations`` (and its estimate) from a spec: ``spec["type"]`` (or ``type``) names
    the simulation, and ``spec["population"]`` (or ``population``) is sent as ``population_id`` or ``population``.
    ``model`` is a level (default: the type's own), an OpenRouter id, ``"provider:model"`` or ``{provider, model}``.
    ``max_cost_usd`` caps what it may spend."""
    rest = dict(spec)
    kind = type or rest.pop("type", None)
    rest.pop("type", None)
    if not kind:
        raise CloudError("A simulation spec names its type, e.g. {\"type\": \"ask\", ...}.", code="invalid_spec",
                         hint="Set \"type\" to one of the types `supposing sim types` lists.")
    pop = population if population is not None else rest.pop("population", None)
    rest.pop("population", None)
    pop_id, inline = population_ref(pop)
    body: dict[str, Any] = {"type": kind, "spec": rest}
    if pop_id:
        body["population_id"] = pop_id
    elif inline is not None:
        body["population"] = inline
    m = api_model(model)
    if m is not None:
        body["model"] = m
    if name:
        body["name"] = name
    if max_cost_usd is not None:
        body["max_cost_usd"] = max_cost_usd
    return body


def chat_body(population: Any, *, model: Any = None, title: str | None = None) -> dict[str, Any]:
    """The JSON body of ``POST /v1/chats`` (and of a first message's estimate): the population as ``population_id``
    or ``population`` (an id, a population dict or a one-line description), and the model (default quick)."""
    pop_id, inline = population_ref(population)
    if pop_id is None and inline is None:
        raise CloudError("A chat is with a population.", code="invalid_population",
                         hint="Pass an id such as \"library:online-shoppers\", or a one-line description such as "
                         "\"US adults who cook at home\".")
    body: dict[str, Any] = {"population_id": pop_id} if pop_id else {"population": inline}
    m = api_model(model)
    if m is not None:
        body["model"] = m
    if title:
        body["title"] = title
    return body

def _population_body(population: Any, name: str | None) -> dict[str, Any]:
    if isinstance(population, StoredPopulation):
        body = population.body()
    elif isinstance(population, Mapping):
        body = dict(population)
    elif isinstance(population, str) and population.strip():
        body = described(population.strip())
    else:
        raise CloudError("A population to save is a population dict or a one-line description.",
                         code="invalid_population")
    body.pop("track_record", None)  # the API builds it from outcomes
    if name:
        body["name"] = name
    if not body.get("name"):
        body["name"] = (body.get("description") or "Population")[:80]
    return body


# --- requests -------------------------------------------------------------------------------------------------------
def _call(method: str, path: str, parse: Callable[[Any], Any], **kw: Any) -> _Call[Any]:
    from .client import _Call

    return _Call(method, path, parse, **kw)


def _page(parse: Callable[[dict[str, Any]], Any]) -> Callable[[Any], Page[Any]]:
    def go(body: Any) -> Page[Any]:
        return Page([parse(x) for x in body.get("data") or []], body.get("next_cursor"))
    return go


def _params(**kw: Any) -> dict[str, Any]:
    return {k: v for k, v in kw.items() if v is not None}


def _none(_: Any) -> None:
    return None


class _SimRequests:
    """Every simulation and population request, as data (sent by the sync and the async client alike)."""

    @staticmethod
    def library() -> _Call[list[StoredPopulation]]:
        return _call("GET", "/v1/populations/library", lambda b: [StoredPopulation.parse(x) for x in b.get("data") or []])

    @staticmethod
    def populations_list(limit: int | None, cursor: str | None) -> _Call[Page[StoredPopulation]]:
        return _call("GET", "/v1/populations", _page(StoredPopulation.parse), params=_params(limit=limit, cursor=cursor))

    @staticmethod
    def populations_create(body: dict[str, Any]) -> _Call[StoredPopulation]:
        return _call("POST", "/v1/populations", StoredPopulation.parse, json=body)

    @staticmethod
    def populations_get(population_id: str) -> _Call[StoredPopulation]:
        return _call("GET", "/v1/populations/%s" % population_id, StoredPopulation.parse)

    @staticmethod
    def populations_update(population_id: str, fields: dict[str, Any]) -> _Call[StoredPopulation]:
        return _call("PATCH", "/v1/populations/%s" % population_id, StoredPopulation.parse, json=fields)

    @staticmethod
    def populations_delete(population_id: str) -> _Call[None]:
        return _call("DELETE", "/v1/populations/%s" % population_id, _none)

    @staticmethod
    def images_upload(name: str, content: bytes) -> _Call[UploadedImage]:
        return _call("POST", "/v1/images", UploadedImage.parse, files=[("file", (name, content))])

    @staticmethod
    def images_get(image_id: str) -> _Call[UploadedImage]:
        return _call("GET", "/v1/images/%s" % image_id, UploadedImage.parse)

    @staticmethod
    def types() -> _Call[list[str]]:
        return _call("GET", "/v1/simulations/types", lambda b: [str(t) for t in b.get("data") or []])

    @staticmethod
    def estimate(body: dict[str, Any]) -> _Call[SimulationEstimate]:
        return _call("POST", "/v1/simulations/estimate", SimulationEstimate.parse, json=body)

    @staticmethod
    def create(body: dict[str, Any]) -> _Call[Simulation]:
        return _call("POST", "/v1/simulations", Simulation.parse, json=body)

    @staticmethod
    def list(type: str | None, population_id: str | None, status: str | None, limit: int | None,
             cursor: str | None) -> _Call[Page[Simulation]]:
        return _call("GET", "/v1/simulations", _page(Simulation.parse),
                     params=_params(type=type, population_id=population_id, status=status, limit=limit, cursor=cursor))

    @staticmethod
    def get(simulation_id: str) -> _Call[Simulation]:
        return _call("GET", "/v1/simulations/%s" % simulation_id, Simulation.parse)

    @staticmethod
    def calls(simulation_id: str, kind: str | None, key_prefix: str | None, status: str | None, limit: int | None,
              cursor: str | None) -> _Call[Page[SimulationCall]]:
        return _call("GET", "/v1/simulations/%s/calls" % simulation_id, _page(SimulationCall.parse),
                     params=_params(kind=kind, key_prefix=key_prefix, status=status, limit=limit, cursor=cursor))

    @staticmethod
    def cancel(simulation_id: str) -> _Call[Simulation]:
        return _call("POST", "/v1/simulations/%s/cancel" % simulation_id, Simulation.parse)

    @staticmethod
    def delete(simulation_id: str) -> _Call[None]:
        return _call("DELETE", "/v1/simulations/%s" % simulation_id, _none)

    @staticmethod
    def anchors(simulation_id: str, anchors: Any) -> _Call[Simulation]:
        return _call("POST", "/v1/simulations/%s/anchors" % simulation_id, Simulation.parse, json={"anchors": anchors})

    @staticmethod
    def outcome(simulation_id: str, outcome: Any) -> _Call[Simulation]:
        return _call("PUT", "/v1/simulations/%s/outcome" % simulation_id, Simulation.parse, json={"outcome": outcome})


    @staticmethod
    def chats_estimate(body: dict[str, Any]) -> _Call[ChatEstimate]:
        return _call("POST", "/v1/chats/estimate", ChatEstimate.parse, json=body)

    @staticmethod
    def chats_create(body: dict[str, Any]) -> _Call[Chat]:
        return _call("POST", "/v1/chats", Chat.parse, json=body)

    @staticmethod
    def chats_list(limit: int | None, cursor: str | None) -> _Call[Page[Chat]]:
        return _call("GET", "/v1/chats", _page(Chat.parse), params=_params(limit=limit, cursor=cursor))

    @staticmethod
    def chats_get(chat_id: str) -> _Call[Chat]:
        return _call("GET", "/v1/chats/%s" % chat_id, Chat.parse)

    @staticmethod
    def chats_delete(chat_id: str) -> _Call[None]:
        return _call("DELETE", "/v1/chats/%s" % chat_id, _none)

    @staticmethod
    def chats_send(chat_id: str, text: str) -> _Call[ChatMessage]:
        return _call("POST", "/v1/chats/%s/messages" % chat_id, ChatMessage.parse, json={"text": text})

    @staticmethod
    def chats_message(chat_id: str, message_id: str) -> _Call[ChatMessage]:
        return _call("GET", "/v1/chats/%s/messages/%s" % (chat_id, message_id), ChatMessage.parse)


S = _SimRequests


def _wait_timeout(simulation_id: str, status: str) -> CloudError:
    return CloudError("Simulation %s is still %s." % (simulation_id, status), code="wait_timeout",
                      hint="It keeps running on the server. Check again with `supposing sim get %s --wait`."
                      % simulation_id)


def _chat_wait_timeout(chat_id: str, status: str) -> CloudError:
    return CloudError("The message is still %s." % status, code="wait_timeout",
                      hint="The replies keep coming on the server. Read them with `supposing chats get %s`." % chat_id)


def _chat_estimate_body(text: str, chat_id: str | None, population: Any, model: Any) -> dict[str, Any]:
    if chat_id is not None:
        return {"chat_id": chat_id, "text": text}
    return {**chat_body(population, model=model), "text": text}


# --- resources ------------------------------------------------------------------------------------------------------
class Populations:
    """Who is simulated: the starter library (``library``) and the workspace's own populations."""

    def __init__(self, c: Client):
        self._c = c

    def library(self) -> list[StoredPopulation]:
        """The starter populations (ids ``library:<slug>``), each with its source and whether it is validated."""
        return self._c.send(S.library())

    def list(self, limit: int | None = None, cursor: str | None = None) -> Page[StoredPopulation]:
        """The workspace's own populations, newest first."""
        return self._c.send(S.populations_list(limit, cursor))

    def iter(self) -> Iterator[StoredPopulation]:
        cursor = None
        while True:
            page = self.list(cursor=cursor)
            yield from page.data
            if not page.next_cursor:
                return
            cursor = page.next_cursor

    def create(self, population: Any, name: str | None = None) -> StoredPopulation:
        """Save a population (a dict with name, description, segments and optionally personas, or a one-line
        description) in the workspace. The API checks it."""
        return self._c.send(S.populations_create(_population_body(population, name)))

    def get(self, population_id: str) -> StoredPopulation:
        """One population in full, by id (or ``library:<slug>``), with its track record."""
        return self._c.send(S.populations_get(population_id))

    def update(self, population_id: str, **fields: Any) -> StoredPopulation:
        """Change only the fields given (name, description, segments, personas, source, size)."""
        return self._c.send(S.populations_update(population_id, fields))

    def delete(self, population_id: str) -> None:
        """Delete a population. Simulations made from it keep their copy."""
        self._c.send(S.populations_delete(population_id))


class Images:
    """Images a simulation shows (an ad, a screenshot, a package), uploaded once and shown by id."""

    def __init__(self, c: Client):
        self._c = c

    def upload(self, image: Any, name: str | None = None) -> UploadedImage:
        """Upload a PNG, JPEG, WebP or GIF (a file path, its bytes, or ``{"media_type", "data"}`` in base64), at
        most 10 MB. Show it in a material as ``{"id": image.id}``. The same file again gives the same image."""
        return self._c.send(S.images_upload(*image_file(image, name)))

    def get(self, image_id: str) -> UploadedImage:
        """An uploaded image, with a fresh ``url``."""
        return self._c.send(S.images_get(image_id))


class Simulations:
    """Simulations on the hosted API: estimate, create (which starts it), wait, read the result, cancel, and the
    evidence behind every number."""

    def __init__(self, c: Client):
        self._c = c
        self._uploaded: dict[str, str] = {}  # image_key -> the id of its upload

    def _image_id(self, image: Mapping[str, Any]) -> str:
        key = image_key(image)
        if key not in self._uploaded:
            self._uploaded[key] = self._c.images.upload(image).id
        return self._uploaded[key]

    def _body(self, spec: Mapping[str, Any], **kw: Any) -> dict[str, Any]:
        body = simulation_body(spec, **kw)
        inline = inline_images(body["spec"])
        if inline:
            body["spec"] = with_image_ids(body["spec"], {id(x): self._image_id(x) for x in inline})
        return body

    def types(self) -> list[str]:
        """The simulation types this server runs."""
        return self._c.send(S.types())

    def estimate(self, spec: Mapping[str, Any], **kw: Any) -> SimulationEstimate:
        """What a simulation would cost, without starting it: the same arguments as :meth:`create`."""
        return self._c.send(S.estimate(self._body(spec, **kw)))

    def create(self, spec: Mapping[str, Any], *, type: str | None = None, population: Any = None, model: Any = None,
               name: str | None = None, max_cost_usd: float | None = None) -> Simulation:
        """Start a simulation from a spec (with ``type``, and ``population`` in it or given here). Holds credit up to
        its most possible cost (capped by ``max_cost_usd``) and returns at once; ``wait`` or ``result`` follows it.
        Images given inline are uploaded first."""
        return self._c.send(S.create(self._body(spec, type=type, population=population, model=model, name=name,
                                                max_cost_usd=max_cost_usd)))

    def get(self, simulation_id: str) -> Simulation:
        """Everything: status, calls, money, the spec and the result (partial while it runs)."""
        return self._c.send(S.get(simulation_id))

    def wait(self, simulation_id: str, on_progress: Callable[[Simulation], None] | None = None,
             poll_interval: float = 1.0, timeout: float | None = None) -> Simulation:
        """Wait until the simulation is done, failed or canceled, and return it. ``on_progress`` gets it at each
        check; past ``timeout`` seconds, ``CloudError`` ``wait_timeout`` (it keeps running on the server)."""
        deadline = time.monotonic() + timeout if timeout else None
        while True:
            sim = self.get(simulation_id)
            if on_progress:
                on_progress(sim)
            if sim.finished:
                return sim
            if deadline and time.monotonic() > deadline:
                raise _wait_timeout(simulation_id, sim.status)
            time.sleep(poll_interval)

    def run(self, spec: Mapping[str, Any], *, on_progress: Callable[[Simulation], None] | None = None,
            poll_interval: float = 1.0, timeout: float | None = None, **kw: Any) -> Simulation:
        """Create a simulation, wait for it and return it finished: ``summary``, ``cautions`` and ``result``. Takes
        :meth:`create`'s arguments."""
        return self.wait(self.create(spec, **kw).id, on_progress=on_progress, poll_interval=poll_interval,
                         timeout=timeout)

    def result(self, simulation_id: str, wait: bool = True, timeout: float | None = None) -> dict[str, Any]:
        """A simulation's result: its sentence (``summary``), ``cautions`` and the type's numbers. Waits for it to
        finish unless ``wait=False``, which returns what it has so far (partial while it runs)."""
        sim = self.wait(simulation_id, timeout=timeout) if wait else self.get(simulation_id)
        return dict(sim.result or {})

    def list(self, type: str | None = None, population_id: str | None = None, status: str | None = None,
             limit: int | None = None, cursor: str | None = None) -> Page[Simulation]:
        """Summaries, newest first: id, type, name, the result's sentence, status, calls and cost."""
        return self._c.send(S.list(type, population_id, status, limit, cursor))

    def calls(self, simulation_id: str, kind: str | None = None, key_prefix: str | None = None,
              status: str | None = None, limit: int | None = None, cursor: str | None = None) -> Page[SimulationCall]:
        """A page of the simulation's calls: key, kind, prompts, reply, what was read from it, tokens and cost."""
        return self._c.send(S.calls(simulation_id, kind, key_prefix, status, limit, cursor))

    def iter_calls(self, simulation_id: str, kind: str | None = None, key_prefix: str | None = None
                   ) -> Iterator[SimulationCall]:
        cursor = None
        while True:
            page = self.calls(simulation_id, kind=kind, key_prefix=key_prefix, limit=PAGE_MAX, cursor=cursor)
            yield from page.data
            if not page.next_cursor:
                return
            cursor = page.next_cursor

    def all_calls(self, simulation_id: str) -> list[SimulationCall]:
        return list(self.iter_calls(simulation_id))

    def cancel(self, simulation_id: str) -> Simulation:
        """Stop it: no more calls are made or paid for; the calls made so far and the result stay."""
        return self._c.send(S.cancel(simulation_id))

    def delete(self, simulation_id: str) -> None:
        self._c.send(S.delete(simulation_id))

    def anchors(self, simulation_id: str, anchors: Any) -> Simulation:
        """Pin levels with real numbers you know and re-read the stored replies: no model call, no charge."""
        return self._c.send(S.anchors(simulation_id, anchors))

    def outcome(self, simulation_id: str, outcome: Any) -> Simulation:
        """Record the real result; the API scores the simulation and adds it to the population's track record."""
        return self._c.send(S.outcome(simulation_id, outcome))


class Chats:
    """Chats with a population: send a message, and a few people of every segment answer in their own words, with
    the chat so far as their context. Each message is paid from credit (one model call a segment); starting a chat
    costs nothing.

        chat = sp.chats.create("library:online-shoppers")
        reply = sp.chats.send(chat.id, "Would you pay $5 a month for free next-day delivery?")
        print(reply.summary)
    """

    def __init__(self, c: Client):
        self._c = c

    def create(self, population: Any, *, model: Any = None, title: str | None = None) -> Chat:
        """Start a chat with a population: an id (``library:<slug>`` or a saved one), a population dict or a
        one-line description. ``model`` is a level (default quick) or an OpenRouter model id."""
        return self._c.send(S.chats_create(chat_body(population, model=model, title=title)))

    def estimate(self, text: str = "Would you try this?", *, chat_id: str | None = None, population: Any = None,
                 model: Any = None) -> ChatEstimate:
        """What a message would cost, free: in a chat (``chat_id``), or in one not started yet (``population`` and
        ``model``, as :meth:`create` takes them)."""
        return self._c.send(S.chats_estimate(_chat_estimate_body(text, chat_id, population, model)))

    def send(self, chat_id: str, text: str, *, wait: bool = True,
             on_progress: Callable[[ChatMessage], None] | None = None, poll_interval: float = 1.0,
             timeout: float | None = None) -> ChatMessage:
        """Send a message and (unless ``wait=False``) wait for every segment's replies. Holds credit up to the
        message's most possible cost; what it does not spend comes back. ``CloudError`` ``chat_busy`` while the
        message before it is still being answered."""
        msg = self._c.send(S.chats_send(chat_id, text))
        if not wait:
            return msg
        return self.wait(chat_id, msg.id, on_progress=on_progress, poll_interval=poll_interval, timeout=timeout)

    def message(self, chat_id: str, message_id: str) -> ChatMessage:
        """One message with its replies so far."""
        return self._c.send(S.chats_message(chat_id, message_id))

    def wait(self, chat_id: str, message_id: str, on_progress: Callable[[ChatMessage], None] | None = None,
             poll_interval: float = 1.0, timeout: float | None = None) -> ChatMessage:
        """Wait until every segment has answered (or the message failed or was canceled) and return it."""
        deadline = time.monotonic() + timeout if timeout else None
        while True:
            msg = self.message(chat_id, message_id)
            if on_progress:
                on_progress(msg)
            if msg.finished:
                return msg
            if deadline and time.monotonic() > deadline:
                raise _chat_wait_timeout(chat_id, msg.status)
            time.sleep(poll_interval)

    def get(self, chat_id: str) -> Chat:
        """A chat in full: its segments and every message with its replies."""
        return self._c.send(S.chats_get(chat_id))

    def list(self, limit: int | None = None, cursor: str | None = None) -> Page[Chat]:
        """The workspace's chats, the latest message first (without their messages)."""
        return self._c.send(S.chats_list(limit, cursor))

    def delete(self, chat_id: str) -> None:
        """Delete a chat and its messages; what a message under way did not spend comes back."""
        self._c.send(S.chats_delete(chat_id))


class AsyncPopulations:
    def __init__(self, c: AsyncClient):
        self._c = c

    async def library(self) -> list[StoredPopulation]:
        return await self._c.send(S.library())

    async def list(self, limit: int | None = None, cursor: str | None = None) -> Page[StoredPopulation]:
        return await self._c.send(S.populations_list(limit, cursor))

    async def iter(self) -> AsyncIterator[StoredPopulation]:
        cursor = None
        while True:
            page = await self.list(cursor=cursor)
            for p in page.data:
                yield p
            if not page.next_cursor:
                return
            cursor = page.next_cursor

    async def create(self, population: Any, name: str | None = None) -> StoredPopulation:
        return await self._c.send(S.populations_create(_population_body(population, name)))

    async def get(self, population_id: str) -> StoredPopulation:
        return await self._c.send(S.populations_get(population_id))

    async def update(self, population_id: str, **fields: Any) -> StoredPopulation:
        return await self._c.send(S.populations_update(population_id, fields))

    async def delete(self, population_id: str) -> None:
        await self._c.send(S.populations_delete(population_id))


class AsyncImages:
    def __init__(self, c: AsyncClient):
        self._c = c

    async def upload(self, image: Any, name: str | None = None) -> UploadedImage:
        return await self._c.send(S.images_upload(*image_file(image, name)))

    async def get(self, image_id: str) -> UploadedImage:
        return await self._c.send(S.images_get(image_id))


class AsyncSimulations:
    def __init__(self, c: AsyncClient):
        self._c = c
        self._uploaded: dict[str, str] = {}  # image_key -> the id of its upload

    async def _image_id(self, image: Mapping[str, Any]) -> str:
        key = image_key(image)
        if key not in self._uploaded:
            self._uploaded[key] = (await self._c.images.upload(image)).id
        return self._uploaded[key]

    async def _body(self, spec: Mapping[str, Any], **kw: Any) -> dict[str, Any]:
        body = simulation_body(spec, **kw)
        inline = inline_images(body["spec"])
        if inline:
            body["spec"] = with_image_ids(body["spec"], {id(x): await self._image_id(x) for x in inline})
        return body

    async def types(self) -> list[str]:
        return await self._c.send(S.types())

    async def estimate(self, spec: Mapping[str, Any], **kw: Any) -> SimulationEstimate:
        return await self._c.send(S.estimate(await self._body(spec, **kw)))

    async def create(self, spec: Mapping[str, Any], *, type: str | None = None, population: Any = None,
                     model: Any = None, name: str | None = None, max_cost_usd: float | None = None) -> Simulation:
        return await self._c.send(S.create(await self._body(spec, type=type, population=population, model=model,
                                                            name=name, max_cost_usd=max_cost_usd)))

    async def get(self, simulation_id: str) -> Simulation:
        return await self._c.send(S.get(simulation_id))

    async def wait(self, simulation_id: str, on_progress: Callable[[Simulation], None] | None = None,
                   poll_interval: float = 1.0, timeout: float | None = None) -> Simulation:
        deadline = time.monotonic() + timeout if timeout else None
        while True:
            sim = await self.get(simulation_id)
            if on_progress:
                on_progress(sim)
            if sim.finished:
                return sim
            if deadline and time.monotonic() > deadline:
                raise _wait_timeout(simulation_id, sim.status)
            await asyncio.sleep(poll_interval)

    async def run(self, spec: Mapping[str, Any], *, on_progress: Callable[[Simulation], None] | None = None,
                  poll_interval: float = 1.0, timeout: float | None = None, **kw: Any) -> Simulation:
        created = await self.create(spec, **kw)
        return await self.wait(created.id, on_progress=on_progress, poll_interval=poll_interval, timeout=timeout)

    async def result(self, simulation_id: str, wait: bool = True, timeout: float | None = None) -> dict[str, Any]:
        sim = await self.wait(simulation_id, timeout=timeout) if wait else await self.get(simulation_id)
        return dict(sim.result or {})

    async def list(self, type: str | None = None, population_id: str | None = None, status: str | None = None,
                   limit: int | None = None, cursor: str | None = None) -> Page[Simulation]:
        return await self._c.send(S.list(type, population_id, status, limit, cursor))

    async def calls(self, simulation_id: str, kind: str | None = None, key_prefix: str | None = None,
                    status: str | None = None, limit: int | None = None, cursor: str | None = None
                    ) -> Page[SimulationCall]:
        return await self._c.send(S.calls(simulation_id, kind, key_prefix, status, limit, cursor))

    async def all_calls(self, simulation_id: str) -> list[SimulationCall]:
        out: list[SimulationCall] = []
        cursor = None
        while True:
            page = await self.calls(simulation_id, limit=PAGE_MAX, cursor=cursor)
            out += page.data
            if not page.next_cursor:
                return out
            cursor = page.next_cursor

    async def cancel(self, simulation_id: str) -> Simulation:
        return await self._c.send(S.cancel(simulation_id))

    async def delete(self, simulation_id: str) -> None:
        await self._c.send(S.delete(simulation_id))

    async def anchors(self, simulation_id: str, anchors: Any) -> Simulation:
        return await self._c.send(S.anchors(simulation_id, anchors))

    async def outcome(self, simulation_id: str, outcome: Any) -> Simulation:
        return await self._c.send(S.outcome(simulation_id, outcome))


class AsyncChats:
    """:class:`Chats`, awaited."""

    def __init__(self, c: AsyncClient):
        self._c = c

    async def create(self, population: Any, *, model: Any = None, title: str | None = None) -> Chat:
        return await self._c.send(S.chats_create(chat_body(population, model=model, title=title)))

    async def estimate(self, text: str = "Would you try this?", *, chat_id: str | None = None,
                       population: Any = None, model: Any = None) -> ChatEstimate:
        return await self._c.send(S.chats_estimate(_chat_estimate_body(text, chat_id, population, model)))

    async def send(self, chat_id: str, text: str, *, wait: bool = True,
                   on_progress: Callable[[ChatMessage], None] | None = None, poll_interval: float = 1.0,
                   timeout: float | None = None) -> ChatMessage:
        msg = await self._c.send(S.chats_send(chat_id, text))
        if not wait:
            return msg
        return await self.wait(chat_id, msg.id, on_progress=on_progress, poll_interval=poll_interval,
                               timeout=timeout)

    async def message(self, chat_id: str, message_id: str) -> ChatMessage:
        return await self._c.send(S.chats_message(chat_id, message_id))

    async def wait(self, chat_id: str, message_id: str, on_progress: Callable[[ChatMessage], None] | None = None,
                   poll_interval: float = 1.0, timeout: float | None = None) -> ChatMessage:
        deadline = time.monotonic() + timeout if timeout else None
        while True:
            msg = await self.message(chat_id, message_id)
            if on_progress:
                on_progress(msg)
            if msg.finished:
                return msg
            if deadline and time.monotonic() > deadline:
                raise _chat_wait_timeout(chat_id, msg.status)
            await asyncio.sleep(poll_interval)

    async def get(self, chat_id: str) -> Chat:
        return await self._c.send(S.chats_get(chat_id))

    async def list(self, limit: int | None = None, cursor: str | None = None) -> Page[Chat]:
        return await self._c.send(S.chats_list(limit, cursor))

    async def delete(self, chat_id: str) -> None:
        await self._c.send(S.chats_delete(chat_id))
