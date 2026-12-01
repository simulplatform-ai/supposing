"""Typed views of API responses. Each keeps the full response in ``raw``, so fields the client does not know yet
are still reachable, and ``to_dict()`` returns exactly what the API sent."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Generic, TypeVar

from ..present import _money, estimate_line

T = TypeVar("T")

FINISHED = ("done", "failed", "canceled")


_FRACTION = re.compile(r"\.(\d+)")


def _dt(v: Any) -> datetime | None:
    if not v:
        return None
    # Before Python 3.11, fromisoformat takes no "Z" and only 3 or 6 fraction digits: pad or cut to 6.
    text = _FRACTION.sub(lambda m: "." + m.group(1)[:6].ljust(6, "0"), str(v).replace("Z", "+00:00"), count=1)
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


@dataclass
class _Model:
    raw: dict[str, Any] = field(repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.raw)


@dataclass
class Page(Generic[T]):
    data: list[T]
    next_cursor: str | None


@dataclass
class Me(_Model):
    org_id: str
    org_name: str
    email: str | None
    via: str
    scope: str | None = None  # an API key's access: "read" (GET only) or "run"

    @classmethod
    def parse(cls, d: dict[str, Any]) -> Me:
        return cls(d, str(d.get("org_id")), d.get("org_name") or "", d.get("email"), d.get("via") or "",
                   d.get("scope"))


@dataclass
class ItemSummary(_Model):
    id: str
    title: str
    n_words: int
    n_chars: int
    source_id: str | None = None  # your id for the item: the import's id column, else from the file name

    @classmethod
    def parse(cls, d: dict[str, Any]) -> ItemSummary:
        return cls(d, str(d["id"]), d.get("title") or "", int(d.get("n_words") or 0), int(d.get("n_chars") or 0),
                   d.get("source_id"))


@dataclass
class Item(ItemSummary):
    text: str = ""

    @classmethod
    def parse(cls, d: dict[str, Any]) -> Item:
        s = ItemSummary.parse(d)
        return cls(d, s.id, s.title, s.n_words, s.n_chars, s.source_id, d.get("text") or "")


@dataclass
class Dataset(_Model):
    id: str
    name: str
    n_items: int
    created_at: datetime | None
    skipped: list[dict[str, Any]] = field(default_factory=list)  # what a push left out, as {path, reason}
    reused: bool = False  # push(reuse=True) found the same items already uploaded
    duplicates: list[dict[str, Any]] = field(default_factory=list)  # likely duplicates the server found

    @classmethod
    def parse(cls, d: dict[str, Any]) -> Dataset:
        return cls(d, str(d["id"]), d.get("name") or "", int(d.get("n_items") or 0), _dt(d.get("created_at")),
                   list(d.get("skipped") or []), False, list(d.get("duplicates") or []))


@dataclass
class Cost:
    """Money for a run in US dollars, as the API names it everywhere: about ``expected``, at most ``max``."""
    expected: float | None  # about what it costs; None when not known (an estimate on your own key)
    max: float | None  # the most it can cost: on credit, what starting holds; None when the price is unknown
    min: float | None  # about what it costs if it stops at the earliest point it can
    per_call: float | None  # about what one comparison costs

    @classmethod
    def parse(cls, d: Any) -> Cost:
        d = d if isinstance(d, dict) else {}
        return cls(d.get("expected"), d.get("max"), d.get("min"), d.get("per_call"))


@dataclass
class Prices:
    usd_per_mtok_input: float  # our price on credit, the list price on your own key
    usd_per_mtok_output: float
    fixed: bool  # on credit: the run is charged at these prices whatever happens to them meanwhile

    @classmethod
    def parse(cls, d: Any) -> Prices | None:
        if not isinstance(d, dict):
            return None
        return cls(float(d["usd_per_mtok_input"]), float(d["usd_per_mtok_output"]), bool(d.get("fixed")))


@dataclass
class Blocker:
    """Why starting the run would be refused now: the code, message and hint ``runs.create`` would raise."""
    code: str
    message: str
    hint: str | None

    @classmethod
    def parse(cls, d: dict[str, Any]) -> Blocker:
        return cls(str(d.get("code") or "error"), str(d.get("message") or ""), d.get("hint"))


@dataclass
class Estimate(_Model):
    type: str
    n_items: int
    calls_max: int  # calls.max: if every round runs
    calls_min: int  # calls.min: if the run stops at the earliest point it can
    cost_usd: Cost
    seconds: float | None
    billed: bool = False  # paid from the workspace's credit (our model key); own-key, mock and claude_cli are not
    held_usd: float | None = None  # billed runs: what starting holds from the credit (cost_usd.max)
    balance_usd: float | None = None  # billed runs: the credit now
    balance_after_usd: float | None = None  # billed runs: the credit once this run holds held_usd
    prices: Prices | None = None
    can_start: bool = True  # runs.create would start it now; else blockers says why
    blockers: list[Blocker] = field(default_factory=list)

    @classmethod
    def parse(cls, d: dict[str, Any]) -> Estimate:
        calls = d.get("calls") or {}
        return cls(d, d.get("type") or "ranking", int(d.get("n_items") or 0), int(calls.get("max") or 0),
                   int(calls.get("min") or 0), Cost.parse(d.get("cost_usd")), d.get("seconds"), bool(d.get("billed")),
                   d.get("held_usd"), d.get("balance_usd"), d.get("balance_after_usd"), Prices.parse(d.get("prices")),
                   bool(d.get("can_start", True)), [Blocker.parse(b) for b in d.get("blockers") or []])

    def describe(self) -> str:
        """One line for a person: items, calls, about what it costs and the most it can, and time. The same line
        the CLI and MCP print (supposing.present.estimate_line)."""
        return estimate_line(self.raw)

    def long_note(self) -> str | None:
        """A sentence when documents are longer than the run reads (they would be cut), with the way to read them
        in full; None when nothing is cut."""
        ld = self.raw.get("long_items") or {}
        n, limit = int(ld.get("count") or 0), int(ld.get("max_chars") or 0)
        if not n and ld.get("fits_model", True):
            return None
        note = ("%d of %d documents are longer than %s characters and would be read only that far."
                % (n, self.n_items, format(limit, ",")) if n else "")
        full, more = ld.get("full_max_chars"), (ld.get("full_cost_usd") or {}).get("max")
        if not ld.get("fits_model", True):
            note += (" The longest pair is too long for this model at that limit: use --max-chars %s or a model "
                     "with a larger context window." % ld.get("model_max_chars"))
        elif full and full > limit:
            extra = (" (up to %s)" % _money(more) if more else "")
            note += " --max-chars %s reads them in full%s." % (full, extra)
        if ld.get("count_over_model"):
            note += " %d are too long for this model even then." % ld["count_over_model"]
        return note.strip()




@dataclass
class ImportPreview(_Model):
    """A spreadsheet the server has parsed, waiting for its column mapping. ``mapping`` is the server's guess."""
    id: str
    filename: str
    format: str
    sheets: list[str]
    sheet: str | None
    n_rows: int
    columns: list[dict[str, Any]]  # name, filled, avg_chars, max_chars, unique, distinct, samples
    mapping: dict[str, Any]  # id_field, title_field, text_fields, metadata_fields
    warnings: list[str]

    @classmethod
    def parse(cls, d: dict[str, Any]) -> ImportPreview:
        return cls(d, str(d["id"]), d.get("filename") or "", d.get("format") or "", list(d.get("sheets") or []),
                   d.get("sheet"), int(d.get("n_rows") or 0), list(d.get("columns") or []),
                   dict(d.get("mapping") or {}), list(d.get("warnings") or []))


@dataclass
class Billing(_Model):
    """The workspace's prepaid credit. Runs on our model key are paid from it; runs on your own key are not."""
    enabled: bool  # False when the server has no payment provider: no top-ups, no billed runs
    balance_usd: float  # available for new runs (what running runs hold is already taken out)
    held_usd: float  # held by queued and running runs, not yet spent
    topup_options_usd: list[int]
    min_topup_usd: int
    max_topup_usd: int
    free_grant_usd: float  # welcome credit every new workspace gets
    topup_url: str | None  # the web page to add credit, when the server says

    @classmethod
    def parse(cls, d: dict[str, Any]) -> Billing:
        return cls(d, bool(d.get("enabled")), float(d.get("balance_usd") or 0), float(d.get("held_usd") or 0),
                   [int(x) for x in d.get("topup_options_usd") or []], int(d.get("min_topup_usd") or 0),
                   int(d.get("max_topup_usd") or 0), float(d.get("free_grant_usd") or 0), d.get("topup_url"))


@dataclass
class Pricing(_Model):
    """What billed runs cost on our model key: each catalogue model at our own price per million tokens read and written
    (``models`` with level, vendor, open_weights, default, example_usd), and a worked example."""
    free_grant_usd: float
    min_topup_usd: int
    max_topup_usd: int
    pricing: str = "catalogue"
    models: list[dict[str, Any]] = field(default_factory=list)  # id, name, level, usd_per_mtok_input/output, ...
    example: dict[str, Any] | None = None  # model, items, rounds, calls, words_per_item, expected_usd, max_usd

    @classmethod
    def parse(cls, d: dict[str, Any]) -> Pricing:
        return cls(d, float(d.get("free_grant_usd") or 0), int(d.get("min_topup_usd") or 0),
                   int(d.get("max_topup_usd") or 0), d.get("pricing") or "catalogue", list(d.get("models") or []),
                   d.get("example"))


@dataclass
class LedgerEntry(_Model):
    """One credit movement: grant, topup, hold (a run reserves its estimate), trueup (unused hold returned),
    refund or adjustment. Positive adds credit."""
    id: str
    kind: str
    amount_usd: float
    run_id: str | None
    note: str | None
    created_at: datetime | None

    @classmethod
    def parse(cls, d: dict[str, Any]) -> LedgerEntry:
        return cls(d, str(d["id"]), d.get("kind") or "", float(d.get("amount_usd") or 0),
                   str(d["run_id"]) if d.get("run_id") else None, d.get("note"), _dt(d.get("created_at")))


@dataclass
class Checkout(_Model):
    """A payment page: send the customer to ``url``. Credit arrives once the payment is confirmed."""
    id: str
    url: str

    @classmethod
    def parse(cls, d: dict[str, Any]) -> Checkout:
        return cls(d, str(d.get("id") or ""), d["url"])


@dataclass
class Calls(_Model):
    """A run's judge calls by state, as the API's ``calls``."""
    total: int
    done: int
    failed: int
    running: int
    pending: int

    @classmethod
    def parse(cls, d: dict[str, Any] | None) -> Calls:
        d = d or {}
        n = {k: int(d.get(k) or 0) for k in ("total", "done", "failed", "running", "pending")}
        return cls(d, n["total"], n["done"], n["failed"], n["running"], n["pending"])


@dataclass
class Run(_Model):
    id: str
    type: str
    name: str
    status: str  # queued | running | done | failed | canceled
    dataset_id: str
    dataset_name: str
    judge: dict[str, Any]
    config: dict[str, Any]  # the run type's settings, sent under its type: for a ranking, rubric, rounds, ...
    max_cost_usd: float | None
    planned_calls: int
    calls: Calls
    round: int
    cost_usd: float  # what it has cost so far: credit charged on our key, the model's cost on your own key
    created_at: datetime | None
    started_at: datetime | None
    finished_at: datetime | None
    stopped_by: str | None = None  # cost_cap | hold | price_unknown: why a done run stopped before its plan
    error: RunFailure | None = None  # why a failed run failed: code (e.g. no_verdicts) and message
    status_message: str | None = None  # the state in words (stopped early, paused); branch on the fields instead

    @property
    def finished(self) -> bool:
        return self.status in FINISHED

    @classmethod
    def parse(cls, d: dict[str, Any]) -> Run:
        kind = d.get("type") or "ranking"
        return cls(d, str(d["id"]), kind, d.get("name") or "", d.get("status") or "", str(d.get("dataset_id")),
                   d.get("dataset_name") or "", dict(d.get("judge") or {}), dict(d.get(kind) or {}),
                   d.get("max_cost_usd"), int(d.get("planned_calls") or 0),
                   Calls.parse(d.get("calls")), int(d.get("round") or 0), float(d.get("cost_usd") or 0),
                   _dt(d.get("created_at")),
                   _dt(d.get("started_at")), _dt(d.get("finished_at")), d.get("stopped_by"),
                   RunFailure.parse(d["error"]) if isinstance(d.get("error"), dict) else None, d.get("status_message"))


@dataclass
class RunFailure:
    """Why a failed run failed. ``code`` is stable (no_verdicts, judge_unreadable, provider_busy, ...)."""
    code: str
    message: str

    @classmethod
    def parse(cls, d: dict[str, Any]) -> RunFailure:
        return cls(str(d.get("code") or "error"), str(d.get("message") or ""))


@dataclass
class LeaderboardEntry(_Model):
    item_id: str
    title: str
    rank: int
    rank_lo: int
    rank_hi: int
    rating: float
    rating_lo: float
    rating_hi: float
    wins: int
    losses: int
    p_top_n: float | None
    source_id: str | None = None
    ties: int = 0  # comparisons the judge called a tie; each counts half a win
    p_first: float | None = None  # the chance this item is the best
    open_end: str | None = None  # "high" (unbeaten) or "low" (winless): that end of the rating range rests on judgement

    @classmethod
    def parse(cls, d: dict[str, Any]) -> LeaderboardEntry:
        return cls(d, str(d["item_id"]), d.get("title") or str(d["item_id"]), int(d["rank"]),
                   int(d.get("rank_lo", d["rank"])), int(d.get("rank_hi", d["rank"])), float(d["rating"]),
                   float(d.get("rating_lo", d["rating"])), float(d.get("rating_hi", d["rating"])),
                   int(d.get("wins") or 0), int(d.get("losses") or 0), d.get("p_top_n"), d.get("source_id"),
                   int(d.get("ties") or 0), d.get("p_first"), d.get("open_end"))


@dataclass
class Results(_Model):
    run_id: str | None
    type: str
    final: bool
    summary: str  # one plain sentence: the verdict
    leaderboard: list[LeaderboardEntry]
    diagnostics: dict[str, Any]
    interval: str | None
    n_draws: int | None

    @classmethod
    def parse(cls, d: dict[str, Any]) -> Results:
        kind = d.get("type") or "ranking"
        body: dict[str, Any] = d.get(kind) or {}
        board = [LeaderboardEntry.parse(e) for e in body.get("leaderboard") or []]
        return cls(d, d.get("run_id"), kind, bool(d.get("final")), d.get("summary") or "", board,
                   dict(body.get("diagnostics") or {}), body.get("interval"), body.get("n_draws"))


@dataclass
class RunEvent(_Model):
    """One event from a run's live stream, the same shape webhooks send: ``run.started``, ``run.progress`` whenever
    calls complete, then one of ``run.done``, ``run.failed`` or ``run.canceled``. ``data`` is the run as lists show
    it (its rubric cut to 300 characters; ``runs.get`` has the rest)."""
    id: str
    type: str
    data: Run
    leaders: list[LeaderboardEntry]  # the current top 3; empty until a call is decided

    @property
    def finished(self) -> bool:
        return self.type in ("run.done", "run.failed", "run.canceled")

    @classmethod
    def parse(cls, d: dict[str, Any]) -> RunEvent:
        return cls(d, str(d.get("id") or ""), d.get("type") or "run.progress", Run.parse(d["data"]),
                   [LeaderboardEntry.parse(e) for e in d.get("leaders") or []])


@dataclass
class Comparison(_Model):
    id: str
    round: int
    item_a: str
    item_b: str
    title_a: str
    title_b: str
    status: str
    winner_item: str | None
    reasoning: str | None
    error: str | None
    cost_usd: float | None
    source_id_a: str | None = None
    source_id_b: str | None = None
    tie: bool = False  # done with no winner: the judge declined to choose, even when asked again
    nudged: bool = False

    @classmethod
    def parse(cls, d: dict[str, Any]) -> Comparison:
        return cls(d, str(d["id"]), int(d.get("round") or 0), str(d.get("item_a")), str(d.get("item_b")),
                   d.get("title_a") or "", d.get("title_b") or "", d.get("status") or "",
                   str(d["winner_item"]) if d.get("winner_item") else None, d.get("reasoning"), d.get("error"),
                   d.get("cost_usd"), d.get("source_id_a"), d.get("source_id_b"), bool(d.get("tie")),
                   bool(d.get("nudged")))
