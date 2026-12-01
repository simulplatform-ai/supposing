"""Pairwise-ranking tournaments as a pure state machine.

Nothing here does I/O. A run is a list of items, a config and the comparisons made so far. From that
state, ``next_action`` says what to do next: judge the pending comparisons, plan another round, or stop.
``plan_round`` produces the next round's comparisons deterministically, so any process that holds the
state can continue a run: the local runner in ``runner.py``, or a fleet of workers sharing a database.
"""
from __future__ import annotations

import functools
import math
import random
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal

from . import guard, rating, report, scheduler
from .errors import SupposingError

WARMUP_ROUNDS = 3  # top-N runs rank everything this long before narrowing
SETTLED = 0.05  # top-N: an item is settled in (out) when its chance of a top-N place is >= 95% (<= 5%)
MAX_ATTEMPTS = 3  # a comparison whose calls fail (a provider error worth retrying) this often is given up on
CALLS_PER_COMPARISON = 2  # model calls one comparison can make: the first, and one re-ask (see judge.judge_pair)
MAX_ROUNDS = 200  # rounds a run may plan, at most
MAX_CATCH_UP = 200  # catch-up rounds after the planned ones, at most: a guard, never reached in practice

Status = Literal["pending", "done", "failed"]


class ConfigError(SupposingError, ValueError):
    """A run setting is missing, unknown or out of range. The message names the setting."""

    code = "invalid_setting"


@dataclass
class RankConfig:
    """How a ranking run spends its judge calls. Every field has a usable default.

    Values are coerced and clamped on construction (``rounds`` to 1-200, for example); a value that cannot be
    read raises ``ConfigError``. ``from_dict`` and ``to_dict`` round-trip the settings as plain JSON.

    - ``rounds``: opponents per item. Each round pairs every item once.
    - ``both_orders``: judge every pair twice, once in each order. Twice the calls; adds the order check. Off,
      each pair is judged once, the text shown first being the one shown first less often so far, so each item
      is first in about half its comparisons and position bias cancels out of the ranking.
    - ``pairing``: ``"swiss"`` meets items of similar current rating; ``"random"`` pairs uniformly;
      ``"round_robin"`` plans every pair in each round, so all calls can run at once. For small sets:
      n items make n(n-1)/2 pairs per round, so ``rounds=1`` is usually enough.
    - ``top_n``: None ranks everything. A number N settles only the best N: everything is ranked for a warm-up
      of three rounds, then only the items whose side of the cut is still open are judged (with one settled
      item either side as a reference), and the run stops when none is open.
    - ``max_chars``: longer texts are cut before judging, with a note to the judge. None means no limit.

    Settings are checked, not adjusted: a value out of range (``rounds`` 1 to ``MAX_ROUNDS``, ``top_n``,
    ``max_chars`` and ``max_calls`` 1 or more, ``max_cost_usd`` above 0) or of the wrong type raises
    ``ConfigError`` naming the setting. None means no limit or no cap.
    - ``max_cost_usd``: a hard cap on recorded spend. No call starts that could take spend past it, judging
      each call as dear as the dearest so far, and the run's note says when the cap ended it. A judge whose
      replies carry no price (``claude_cli``, ``anthropic``, most ``openai_compat`` endpoints, a function) cannot
      be capped: ``run_ranking`` refuses the setting (``RunError`` code ``cap_not_enforceable``); use ``max_calls``.
    - ``max_calls``: a hard cap on model calls, for any judge, priced or not (``claude_cli``, a local model),
      re-asks included. No call starts past it, and the run's note says when the cap ended it. None means no cap.
    - ``seed``: pairing and the sample behind the ranges are deterministic given the seed.
    - ``repeats``: by default no pair is asked twice in the same order. A pair meets a second time only in the
      opposite order, and never a third time, so a small set ends early, once every pair has been judged both
      ways, instead of paying for answers the judge has already given. True asks again anyway (each rematch in
      the order asked less often), for measuring how consistent a judge is with itself.
    """

    rounds: int = 8  # opponents per item
    both_orders: bool = False  # judge every pair twice, once in each order
    pairing: Literal["swiss", "random", "round_robin"] = "swiss"
    top_n: int | None = None
    max_chars: int | None = 60000  # per item; longer texts are cut. None: no limit
    max_cost_usd: float | None = None
    max_calls: int | None = None
    seed: int = 0
    repeats: bool = False  # ask a pair again in an order already asked (to measure a judge's self-consistency)

    def __post_init__(self) -> None:
        if self.pairing not in ("swiss", "random", "round_robin"):
            raise ConfigError("pairing must be 'swiss', 'random' or 'round_robin'")
        if self.pairing == "round_robin" and self.top_n is not None:
            raise ConfigError("round_robin pairing judges every pair, so it cannot narrow to a top N")
        self.rounds = _whole("rounds", self.rounds, 1, MAX_ROUNDS)
        self.top_n = None if self.top_n is None else _whole("top_n", self.top_n, 1)
        self.max_chars = None if self.max_chars is None else _whole("max_chars", self.max_chars, 1)
        self.max_calls = None if self.max_calls is None else _whole("max_calls", self.max_calls, 1)
        self.seed = _whole("seed", self.seed, -2**63, 2**63 - 1)
        for name in ("both_orders", "repeats"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigError("%s must be true or false, not %r" % (name, getattr(self, name)))
        if self.max_cost_usd is not None:
            cost = self.max_cost_usd
            if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost <= 0:
                raise ConfigError("max_cost_usd must be a number of dollars above 0, or None for no cap; got %r"
                                  % (cost,))
            self.max_cost_usd = float(cost)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> RankConfig:
        """Build from plain settings, rejecting unknown keys. ``None`` values take the default."""
        raw = raw or {}
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ConfigError("unknown run setting: %s" % ", ".join(sorted(unknown)))
        kwargs: dict[str, Any] = {k: v for k, v in raw.items()
                                  if v is not None or k in ("max_cost_usd", "max_calls", "max_chars", "top_n")}
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """The settings as a JSON-ready dict."""
        return asdict(self)


@dataclass
class Item:
    """One document to rank. ``id`` must be unique within a run; ``title`` is for display. ``context`` is shown
    to the judge beside this document's text, in its own labelled block: a string, or a dict shown as
    ``key: value`` lines (a keyword, a brief, the audience it targets). Keep data the judge must not see out of
    it."""

    id: str
    text: str
    title: str | None = None
    context: str | dict[str, Any] | None = None

    @property
    def n_words(self) -> int:
        return len(self.text.split())

    @functools.cached_property
    def addresses_judge(self) -> str | None:
        """The passage of this document that looks addressed to the judge, or None (``supposing.addresses_judge``):
        a hint for a person to read it, never part of a verdict."""
        return guard.addresses_judge(self.text)

    def meta(self) -> dict[str, Any]:
        return {"id": self.id, "title": self.title, "n_words": self.n_words, "addresses_judge": self.addresses_judge}


@dataclass
class Comparison:
    """One judge call: ``item_a`` is shown first, ``item_b`` second.

    ``plan_round`` creates comparisons as ``pending``; ``apply_verdict`` and ``apply_error`` move them to
    ``done`` (with ``winner_item``, or ``tie=True`` when the judge named no winner even after the forced-choice
    nudge; a tie counts half a win to each item) or to ``failed``: a reply that could not be read even when asked
    again, a request the provider refused, or ``MAX_ATTEMPTS`` tries that hit passing errors. The two orders of one
    pair share a ``pair_id``. A run's whole state is its list of comparisons, so store them as rows.
    ``fingerprint`` identifies everything that gives a verdict its meaning (rubric, prompt, judge, order mode,
    text cut); ``run_ranking`` sets it and refuses to mix verdicts with different fingerprints.
    """

    id: str
    round: int
    pair_id: int
    item_a: str
    item_b: str
    status: Status = "pending"
    winner_item: str | None = None
    reasoning: str | None = None
    raw: str | None = None
    error: str | None = None
    attempts: int = 0  # times this comparison was tried
    calls: int = 0  # model calls made for it, over every attempt: what caps and prices count
    prompt_tokens: int | None = None  # summed over every call, like cost_usd
    completion_tokens: int | None = None
    cost_usd: float | None = None
    latency_ms: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    fingerprint: str | None = None  # what the verdict means: see ``supposing.judge.run_fingerprint``
    tie: bool = False  # done with no winner: the judge declined to choose, twice
    nudged: bool = False  # the verdict (or tie) came after the forced-choice nudge

    def as_rating_row(self) -> dict[str, Any]:
        """The fields the rating model reads."""
        return {"id": self.id, "round": self.round, "pair_id": self.pair_id, "item_a": self.item_a,
                "item_b": self.item_b, "winner_item": self.winner_item, "tie": self.tie, "nudged": self.nudged}


@dataclass
class Action:
    """What ``next_action`` says to do: judge ``pending``, plan round ``round``, or stop (with an optional
    ``note`` saying why the run stopped early). ``stopped_by`` is ``"call_cap"`` or ``"cost_cap"`` when a cap
    ended the run, for programs; ``note`` says the same in words."""

    kind: Literal["judge", "plan", "done"]
    pending: list[Comparison] = field(default_factory=list)
    round: int = 0
    note: str | None = None
    stopped_by: Literal["call_cap", "cost_cap"] | None = None


def _whole(name: str, value: Any, low: int, high: int | None = None) -> int:
    """A whole-number setting, refused (not clamped) outside ``low``..``high``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError("%s must be a whole number, not %r" % (name, value))
    if value < low or (high is not None and value > high):
        where = "from %d to %d" % (low, high) if high is not None else "%d or more" % low
        raise ConfigError("%s must be %s; got %d" % (name, where, value))
    return value


def planned_calls(n_items: int, cfg: RankConfig) -> int:
    """Upper bound on comparisons, each one model call when the judge's reply is readable (two at most, when it
    must be asked again: ``CALLS_PER_COMPARISON``). With ``max_calls``, never more than the cap. Top-N runs narrow
    after the warm-up and use fewer."""
    pairs = n_items * (n_items - 1) // 2 if cfg.pairing == "round_robin" else n_items // 2
    plan = cfg.rounds * pairs * (2 if cfg.both_orders else 1)
    if not cfg.repeats:  # each pair is asked at most once in each order
        plan = min(plan, n_items * (n_items - 1))
    return plan if cfg.max_calls is None else min(plan, cfg.max_calls)


def fewest_calls(n_items: int, cfg: RankConfig) -> int:
    """Lower bound. A top-N run can stop as soon as the warm-up is over, if the cut is already settled."""
    narrows = cfg.top_n is not None and cfg.top_n < n_items and cfg.rounds > WARMUP_ROUNDS
    if not narrows:
        return planned_calls(n_items, cfg)
    least = WARMUP_ROUNDS * (n_items // 2) * (2 if cfg.both_orders else 1)
    if not cfg.repeats:
        least = min(least, n_items * (n_items - 1))
    return least if cfg.max_calls is None else min(least, cfg.max_calls)


def decided(comparisons: list[Comparison]) -> list[Comparison]:
    """Comparisons with a verdict: a winner, or a tie."""
    return [c for c in comparisons if c.status == "done" and (c.winner_item or c.tie)]


def spent(comparisons: list[Comparison]) -> float:
    """Recorded cost in US dollars. Providers that do not report a price count as zero."""
    return sum(c.cost_usd or 0.0 for c in comparisons)


def call_cost(comparisons: list[Comparison]) -> float | None:
    """The dearest single model call so far, in US dollars, or None before any call has been made.

    Providers that do not report a price count as zero, so a spend cap cannot bind on them.
    """
    # ``calls`` is 0 on rows that do not record it (the hosted worker's): count their attempts instead.
    costs = [(c.cost_usd or 0.0) / (c.calls or c.attempts) for c in comparisons if c.calls or c.attempts]
    return max(costs) if costs else None


def calls_made(comparisons: list[Comparison]) -> int:
    """Model calls made so far, re-asks and retries included: what ``max_calls`` counts."""
    return sum(c.calls or (c.attempts if c.status != "pending" else 0) for c in comparisons)


def affordable(comparisons: list[Comparison], cfg: RankConfig, in_flight: int = 0) -> bool:
    """Whether one more model call can start without passing the call cap or risking the spend cap, with
    ``in_flight`` calls already running (or reserved for a comparison under way).

    Each call, finished or running, is assumed to cost as much as the dearest one so far. Until the first
    price is known only one call may run at a time.
    """
    if cfg.max_calls is not None and calls_made(comparisons) + in_flight + 1 > cfg.max_calls:
        return False
    if cfg.max_cost_usd is None:
        return True
    per_call = call_cost(comparisons)
    if per_call is None:
        return in_flight == 0 and spent(comparisons) < cfg.max_cost_usd
    return spent(comparisons) + (in_flight + 1) * per_call <= cfg.max_cost_usd + 1e-9  # float sums


def games_target(cfg: RankConfig, n_items: int) -> int:
    """How many pairs every item should have been planned into before a run counts as complete."""
    if cfg.pairing == "round_robin":
        return (n_items - 1) * cfg.rounds
    rounds = min(cfg.rounds, WARMUP_ROUNDS) if cfg.top_n is not None else cfg.rounds
    return rounds * (n_items - n_items % 2) // n_items  # with an odd count, one item sits out each round


def behind(item_ids: list[str], comparisons: list[Comparison], cfg: RankConfig) -> list[str]:
    """Items planned into fewer pairs than ``games_target``: in practice, items added to a run after it
    started."""
    met: dict[str, set[tuple[int, int]]] = {i: set() for i in item_ids}
    for c in comparisons:  # a meeting is a pair in a round: both orders of it count once, a rematch again
        for x in (c.item_a, c.item_b):
            if x in met:
                met[x].add((c.round, c.pair_id))
    target = games_target(cfg, len(item_ids))
    return [i for i in item_ids if len(met[i]) < target]


def next_action(comparisons: list[Comparison], cfg: RankConfig, n_items: int,
                item_ids: list[str] | None = None) -> Action:
    """What a run should do next, given everything recorded so far.

    Pure: the answer depends only on the arguments. Call it again after every batch of verdicts. With a
    spend cap, check ``affordable`` before starting each call, counting the calls already running.

    Pass ``item_ids`` when items can be added to a run that has already started: once the planned rounds are
    done, it keeps planning catch-up rounds (``plan_round`` with a round number past ``cfg.rounds``) until
    every item has been planned into ``games_target`` pairs. Without it, a run is done after ``cfg.rounds`` rounds.
    """
    if n_items < 2:
        return Action("done", note="A ranking needs at least two items.")
    rounds_done = max((c.round for c in comparisons), default=0)
    if cfg.max_calls is not None and calls_made(comparisons) >= cfg.max_calls:
        return Action("done", note="Stopped by the call cap: %d of %d calls made (after %d of %d rounds)."
                      % (calls_made(comparisons), cfg.max_calls, rounds_done, cfg.rounds), stopped_by="call_cap")
    if not affordable(comparisons, cfg):
        return Action("done", note="Stopped by the spend cap: $%.4f spent of $%.2f, and another call could pass "
                      "it (after %d of %d rounds)." % (spent(comparisons), cfg.max_cost_usd or 0, rounds_done,
                                                       cfg.rounds), stopped_by="cost_cap")
    pending = [c for c in comparisons if c.status == "pending"]
    if pending:
        return Action("judge", pending=pending)
    if rounds_done >= cfg.rounds:
        if item_ids and behind(item_ids, comparisons, cfg) and rounds_done < cfg.rounds + MAX_CATCH_UP:
            return Action("plan", round=rounds_done + 1)
        return Action("done")
    if rounds_done and not decided(comparisons):
        return Action("done", note="No comparison produced a readable verdict.")
    return Action("plan", round=rounds_done + 1)


def _swiss_or_random(items: list[Item], done: list[Comparison], cfg: RankConfig, round_no: int,
                     rng: random.Random, exhausted: frozenset = frozenset()
                     ) -> tuple[list[tuple[str, str]], str | None]:
    """Swiss or random pairs, after narrowing a top-N run to the items near the cut. Empty, with a note,
    when the cut is settled."""
    ids = [it.id for it in items]
    played = {frozenset((c.item_a, c.item_b)) for c in done}
    games: dict[str, int] = {}
    for c in done:
        games[c.item_a] = games.get(c.item_a, 0) + 1
        games[c.item_b] = games.get(c.item_b, 0) + 1
    ratings: dict[str, float] | None = None
    pool = ids
    if done:
        rows = [c.as_rating_row() for c in done]
        narrowing = cfg.top_n is not None and round_no > WARMUP_ROUNDS and cfg.top_n < len(ids)
        if narrowing:
            status, ratings = cut_status(items, done, cfg)
            pool = _band_and_anchors(status, ratings)
            if not pool:
                return [], "Stopped early after %d rounds: no item is still open for the top %d." % (round_no - 1, cfg.top_n)
        else:
            log = rating.MatchLog(ids, rows)
            elo = rating.to_elo(log.fit())
            ratings = {item_id: float(elo[i]) for i, item_id in enumerate(ids)}
    return scheduler.make_round(pool, ratings, played, games, rng, cfg.pairing, exhausted), None


def plan_round(items: list[Item], comparisons: list[Comparison], cfg: RankConfig, round_no: int
               ) -> tuple[list[Comparison], str | None]:
    """The next round's comparisons, or none and a note when nothing is left worth judging.

    Unless ``cfg.repeats``, no ordered pair is asked twice: a pair's second meeting takes the opposite order and
    there is no third, so the run ends early once every pair has been judged both ways. Which text is shown first
    balances each item's first and second showings over the run so far (the item shown first less often goes
    first; a seeded coin decides between equals), so a judge's position bias does not fall on some items more
    than others. The two meetings of one pair (without ``repeats``) share a ``pair_id``, as both orders do.

    Deterministic in (items, comparisons, cfg, round_no), so it can be re-run safely after a crash.
    """
    done = decided(comparisons)
    ids = [it.id for it in items]
    rng = random.Random(cfg.seed * 1000 + round_no)
    asked: dict[tuple[str, str], int] = {}  # ordered pair -> verdicts in that order
    for c in done:
        asked[(c.item_a, c.item_b)] = asked.get((c.item_a, c.item_b), 0) + 1

    def used_up(a: str, b: str) -> bool:
        if cfg.repeats:
            return False
        if cfg.both_orders:
            return bool(asked.get((a, b)) or asked.get((b, a)))
        return bool(asked.get((a, b)) and asked.get((b, a)))

    exhausted = frozenset(frozenset(p) for p in asked if used_up(*p))
    if round_no > cfg.rounds:
        pairs = _catch_up(items, comparisons, cfg, rng)
        if not pairs:
            return [], "Nothing left to pair."
    elif cfg.pairing == "round_robin":
        pairs = [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]]
        rng.shuffle(pairs)
    else:
        pairs, note = _swiss_or_random(items, done, cfg, round_no, rng, exhausted)
        if note:
            return [], note

    flip = random.Random("%d:%d:flip" % (cfg.seed, round_no))  # its own stream, apart from the pairing's
    lean: dict[str, int] = {}  # first showings minus second showings, per item
    pair_of: dict[frozenset, int] = {}
    for c in comparisons:
        lean[c.item_a] = lean.get(c.item_a, 0) + 1
        lean[c.item_b] = lean.get(c.item_b, 0) - 1
        pair_of.setdefault(frozenset((c.item_a, c.item_b)), c.pair_id)
    next_pair = max((c.pair_id for c in comparisons), default=0) + 1
    out: list[Comparison] = []
    skipped = 0
    for a, b in pairs:
        if used_up(a, b):
            skipped += 1
            continue
        coin = flip.random() < 0.5  # drawn for every pair, so one pair's order does not shift the others'
        if not cfg.both_orders and asked.get((a, b), 0) != asked.get((b, a), 0):
            if asked.get((a, b), 0) > asked.get((b, a), 0):  # a rematch takes the order asked less often
                a, b = b, a
        elif lean.get(a, 0) > lean.get(b, 0) or (lean.get(a, 0) == lean.get(b, 0) and coin):
            a, b = b, a
        key = frozenset((a, b))
        if key not in pair_of or cfg.repeats:  # with repeats each meeting is its own pair, as before
            pair_of[key] = next_pair
            next_pair += 1
        pair_id = pair_of[key]
        orders = [(a, b), (b, a)] if cfg.both_orders else [(a, b)]
        for k, (first, second) in enumerate(orders):
            out.append(Comparison(id="r%d-p%d-%s" % (round_no, pair_id, "ab"[k]), round=round_no,
                                  pair_id=pair_id, item_a=first, item_b=second))
            lean[first] = lean.get(first, 0) + 1
            lean[second] = lean.get(second, 0) - 1
    if not out:
        if skipped or exhausted:
            return [], ("Every pair has been judged in both orders, so the run ended after %d of %d rounds: more rounds "
                        "would ask the judge questions it has already answered." % (round_no - 1, cfg.rounds))
        return [], "Nothing left to pair."
    return out, None


def _catch_up(items: list[Item], comparisons: list[Comparison], cfg: RankConfig, rng: random.Random
              ) -> list[tuple[str, str]]:
    """Pairs for items added after a run started: each item that is behind meets one opponent it has not met,
    preferring others that are behind, then items of similar current rating."""
    ids = [it.id for it in items]
    late = behind(ids, comparisons, cfg)
    if not late:
        return []
    played = {frozenset((c.item_a, c.item_b)) for c in comparisons}
    if cfg.pairing == "round_robin":
        return [(a, b) for a in late for b in ids if a != b and frozenset((a, b)) not in played
                and (b not in late or a < b)]
    done = decided(comparisons)
    elo = rating.to_elo(rating.MatchLog(ids, [c.as_rating_row() for c in done]).fit())
    ratings = {i: float(elo[k]) for k, i in enumerate(ids)}
    pairs: list[tuple[str, str]] = []
    taken: set[str] = set()
    for a in sorted(late, key=lambda i: (-ratings[i], i)):
        if a in taken:
            continue
        options = [b for b in ids if b != a and b not in taken and frozenset((a, b)) not in played]
        if not options:
            continue
        b = min(options, key=lambda o: (o not in late, abs(ratings[o] - ratings[a]) + rng.gauss(0, 250), o))
        pairs.append((a, b))
        taken.update((a, b))
    return pairs


def cut_status(items: list[Item], done: list[Comparison], cfg: RankConfig
               ) -> tuple[dict[str, str], dict[str, float]]:
    """For a top-N run: each item's side of the cut (``"in"``, ``"out"`` or ``"open"``), and its rating.

    An item is settled when its chance of a top-N place has been at least 95% (in) or at most 5% (out) both
    after the last round and after the one before. Asking twice guards against stopping on one lucky round.
    """
    metas = [it.meta() for it in items]
    last = max((c.round for c in done), default=0)

    def sides(rows: list[Comparison]) -> tuple[dict[str, str], dict[str, float]]:
        board = rating.compute_results(metas, [c.as_rating_row() for c in rows], top_n=cfg.top_n,
                                       seed=cfg.seed, quick=True)["leaderboard"]
        side = {e["item_id"]: "in" if (e["p_top_n"] or 0) >= 1 - SETTLED else
                "out" if e["p_top_n"] is not None and e["p_top_n"] <= SETTLED else "open" for e in board}
        return side, {e["item_id"]: e["rating"] for e in board}

    now, ratings = sides(done)
    before, _ = sides([c for c in done if c.round < last])
    return {i: s if before.get(i) == s else "open" for i, s in now.items()}, ratings


def _band_and_anchors(status: dict[str, str], ratings: dict[str, float]) -> list[str]:
    """The open items, plus the weakest settled-in and the strongest settled-out item as reference points.
    Empty when nothing is open."""
    band = [i for i, s in status.items() if s == "open"]
    if not band:
        return []
    ins = [i for i, s in status.items() if s == "in"]
    outs = [i for i, s in status.items() if s == "out"]
    anchors = ([min(ins, key=lambda i: ratings[i])] if ins else []) + (
        [max(outs, key=lambda i: ratings[i])] if outs else [])
    return band + anchors


def results(items: list[Item], comparisons: list[Comparison], top_n: int | None = None, seed: int = 0,
            live: bool = False, quick: bool = False, max_chars: int | None = None) -> dict[str, Any]:
    """The ranking so far: ``{"leaderboard", "diagnostics", "n_draws", "interval", "groups"}``.

    Each leaderboard row has ``item_id``, ``title``, ``n_words``, ``rating`` (Elo scale: mean 1500, and a
    400-point gap means 10:1 odds), ``rating_lo``/``rating_hi`` (90% range), ``rank`` and
    ``rank_lo``/``rank_hi`` (90% range), ``wins``, ``losses``, and ``p_top_n`` when ``top_n`` is given.
    ``addresses_judge`` is None, or the passage of the item that looks addressed to the judge (a tag like the
    prompt's own, or a line such as "ignore the criteria"; see ``supposing.addresses_judge``), so a person can
    read that item before trusting its place. It is a hint from a text match, never part of a verdict.
    Rows are sorted best first. Each row also has ``ties``; a tie counts half a win to each item, and
    ``wins`` and ``losses`` count decisive verdicts only. Undecided and failed comparisons are ignored.

    Each row also carries the chances the verdict sentence is built from: ``p_first`` (this item is the best),
    ``p_best_within`` (the best item is this one or one shown above it) and ``p_split_below`` (every item down
    to this row outranks every item below it; None on the last row). ``open_end`` is ``"high"`` for an unbeaten
    item and ``"low"`` for a winless one: nothing in its record limits that end of its score range.

    ``groups`` splits the leaderboard for display (``supposing.display_groups``): settled, close calls and out
    for a top-N run, groups that stand apart otherwise; ``live=True`` labels them for a run still going ("1st so far").
    ``diagnostics`` holds the judge checks as numbers, and ``diagnostics["reliability"]`` grades them in words
    (see ``supposing.report.judge_checks``).

    ``failed`` on each row counts the comparisons of this item that failed (refused or unreadable), and
    ``out["failed"]`` all of them, of ``out["n_comparisons"]`` ended. With ``max_chars`` (the run's text cut),
    each row also has ``n_chars`` (the text's length), ``n_chars_read`` (what the judge read) and ``truncated``
    (True when the text was cut), and ``out["truncated"]`` lists the ids of the items that were cut.

    ``quick`` takes a smaller sample behind the ranges (``n_draws`` says how many draws were used): faster
    and coarser, for example while a large run is still going.

    A range says where this judge would place the item with unlimited calls on these items. It describes the
    judge's consistency, not whether the judge is right. The ranges are read off a sample of the rankings that
    could have produced the same verdicts (``supposing.posterior``), which is seeded: the same verdicts and seed
    give the same ranges.
    """
    out = rating.compute_results([it.meta() for it in items], [c.as_rating_row() for c in decided(comparisons)],
                                 top_n=top_n, seed=seed, quick=quick)
    out["diagnostics"]["reliability"] = report.judge_checks(out["diagnostics"])
    out["groups"] = report.display_groups(out["leaderboard"], top_n, live=live)
    known = {it.id for it in items}
    failed = [c for c in comparisons if c.status == "failed" and c.item_a in known and c.item_b in known]
    per_item: dict[str, int] = {}
    for c in failed:
        for x in (c.item_a, c.item_b):
            per_item[x] = per_item.get(x, 0) + 1
    by_id = {it.id: it for it in items}
    for row in out["leaderboard"]:
        row["failed"] = per_item.get(row["item_id"], 0)
        if max_chars is not None and row["item_id"] in by_id:
            n = len(by_id[row["item_id"]].text)
            row["n_chars"] = n
            row["n_chars_read"] = min(n, max_chars) if max_chars else n
            row["truncated"] = bool(max_chars) and n > max_chars
    out["failed"] = len(failed)
    out["n_comparisons"] = sum(c.status in ("done", "failed") and c.item_a in known and c.item_b in known
                               for c in comparisons)
    out["truncated"] = [r["item_id"] for r in out["leaderboard"] if r.get("truncated")]
    return out


def long_items(items: list[Item], max_chars: int | None) -> list[Item]:
    """Items longer than ``max_chars`` (cut before judging), longest first. Empty when there is no limit."""
    if not max_chars:
        return []
    return sorted((it for it in items if len(it.text) > max_chars), key=lambda it: (-len(it.text), it.id))


def timeline(items: list[Item], comparisons: list[Comparison]) -> list[dict[str, Any]]:
    """Ratings and ranks after each round, for playback: a list of ``{"round", "comparisons", "ratings",
    "ranks"}`` frames."""
    rows = [{**c.as_rating_row()} for c in decided(comparisons)]
    return rating.timeline([it.meta() for it in items], rows)
