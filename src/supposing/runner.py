"""Running a ranking to completion in one process."""
from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import os
import warnings
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from . import judge as jd
from . import report
from .errors import SupposingError
from .judge import Example, JudgePrompt, Verdict
from .providers import Provider, ProviderError, make_provider
from .ranking import (
    SETTLED,
    Comparison,
    Item,
    RankConfig,
    affordable,
    decided,
    next_action,
    plan_round,
    planned_calls,
    results,
    spent,
)
from .rubric import Rubric, as_text
from .store import MemoryStore, RunStore

DEFAULT_MODEL = "anthropic/claude-haiku-5.5"


class RunError(SupposingError, RuntimeError):
    """A run cannot continue: the provider refused the run for good (bad key, no credit, unknown model:
    ``code="judge_unavailable"``), the first comparisons all failed (``"judge_failing"``), the items are invalid,
    or the store holds verdicts made under a different rubric, prompt or judge. A refusal of one request (input
    too long for the model, a moderation flag) fails only that comparison; the run goes on. With a ``SQLiteStore``, fix the cause and run again to continue where it stopped.

    ``code`` is a stable name for the cause (``"state_mismatch"``, ``"run_failed"``) and ``hint`` says what to
    do, when there is something to say."""

    def __init__(self, message: str, code: str = "run_failed", hint: str | None = None):
        super().__init__(message, code=code, hint=hint)


@dataclass
class Ranking:
    """A finished run.

    ``leaderboard`` and ``diagnostics`` are as described in ``supposing.results``. ``fingerprint`` identifies
    what the verdicts mean (``supposing.jd.run_fingerprint``): two runs with the same fingerprint asked the
    same judge the same question. ``comparisons`` holds every
    judge call with its verdict and reasoning. ``note`` says why the run stopped early, if it did. ``cost_usd``
    is the recorded spend (zero for providers that do not report a price). ``summary`` is the verdict in plain
    words (``supposing.summarize``). ``interval`` is the level of every range and ``n_draws`` the size of
    the sample behind them. ``groups`` is the leaderboard split for display (``supposing.display_groups``). ``calls_saved`` is how many calls fewer than the fixed plan
    (``planned_calls``) the run made, when a top-N run stopped early or the spend cap was reached.
    ``stopped_by`` is ``"call_cap"`` or ``"cost_cap"`` when ``max_calls`` or ``max_cost_usd`` ended the run before
    its plan, ``"failures"`` when the judge stopped working part way (a whole round failed after earlier
    verdicts), else None: check it rather than parsing ``note``. ``failed`` counts the comparisons that failed
    (each row's ``failed`` says whose), and ``truncated`` lists the items longer than ``max_chars``, which the
    judge read only up to that length (each row has ``n_chars``, ``n_chars_read`` and ``truncated``); the summary
    says both when they matter, and a truncation also raises a ``UserWarning``.
    """

    leaderboard: list[dict[str, Any]]
    diagnostics: dict[str, Any]
    comparisons: list[Comparison]
    note: str | None
    cost_usd: float
    summary: str
    interval: str = "90%"
    calls_saved: int = 0
    groups: list[dict[str, Any]] = field(default_factory=list)
    fingerprint: str = ""
    n_draws: int = 0
    stopped_by: str | None = None
    failed: int = 0
    truncated: list[str] = field(default_factory=list)
    judge: dict[str, Any] = field(default_factory=dict)
    config: RankConfig = field(default_factory=RankConfig)
    rubric: str = ""

    def top(self, n: int) -> list[dict[str, Any]]:
        """The best ``n`` leaderboard rows."""
        return self.leaderboard[:n]

    def to_dict(self, comparisons: bool = False) -> dict[str, Any]:
        """The run and its results as JSON-ready dicts, in the API's shapes: what ``supposing rank --json`` prints
        (``{"run", "results"}``, and ``"comparisons"`` with ``comparisons=True``)."""
        cfg = self.config
        settings = {k: v for k, v in cfg.to_dict().items() if k not in ("max_cost_usd", "max_calls")}
        body = {"leaderboard": self.leaderboard, "diagnostics": self.diagnostics, "interval": self.interval,
                "n_draws": self.n_draws, "groups": self.groups, "failed": self.failed, "truncated": self.truncated,
                "max_chars": cfg.max_chars}
        run = {"id": None, "type": "ranking", "status": "done", "judge": self.judge,
               "ranking": {"rubric": self.rubric, **settings}, "max_cost_usd": cfg.max_cost_usd,
               "max_calls": cfg.max_calls, "status_message": self.note, "stopped_by": self.stopped_by,
               "fingerprint": self.fingerprint,
               "calls": {"total": len(self.comparisons), "done": sum(c.status == "done" for c in self.comparisons),
                         "failed": sum(c.status == "failed" for c in self.comparisons), "running": 0,
                         "pending": sum(c.status == "pending" for c in self.comparisons)},
               "cost_usd": self.cost_usd}
        out: dict[str, Any] = {"run": run, "results": {"run_id": None, "type": "ranking", "final": True,
                                                       "summary": self.summary, "ranking": body}}
        if comparisons:
            titles = {r["item_id"]: r.get("title") for r in self.leaderboard}
            out["comparisons"] = [comparison_dict(c, titles) for c in self.comparisons]
        return out


def comparison_dict(c: Comparison, titles: Mapping[str, str | None]) -> dict[str, Any]:
    """A judge call in the API's comparison shape: item_a was shown first."""
    return {"id": c.id, "round": c.round, "item_a": c.item_a, "item_b": c.item_b,
            "title_a": titles.get(c.item_a) or c.item_a, "title_b": titles.get(c.item_b) or c.item_b,
            "status": c.status, "winner_item": c.winner_item, "tie": bool(c.tie), "nudged": bool(c.nudged),
            "reasoning": c.reasoning, "error": c.error}


Progress = Callable[[int, int], None]  # (judged so far, comparisons planned so far)
# A judge you write: given the two items in the order the library chose (a is shown first) and the rubric,
# return "A" or "B", a Verdict, or a dict with "winner" (and optionally "reasoning" and more fields).
JudgeFunction = Callable[[Item, Item, "str | Rubric"], "str | Verdict | dict[str, Any] | Awaitable[Any]"]


def _is_provider(judge_: Any) -> bool:
    return hasattr(judge_, "complete")


async def _call_function(fn: JudgeFunction, a: Item, b: Item, rubric: str | Rubric) -> Verdict:
    if inspect.iscoroutinefunction(fn):
        result = await fn(a, b, rubric)
    else:
        result = await asyncio.to_thread(fn, a, b, rubric)
        if inspect.isawaitable(result):
            result = await result
    return jd.verdict_from(result)


async def run_ranking(
    items: Sequence[Item],
    rubric: str | Rubric,
    judge: str | Provider | JudgeFunction = "quick",
    config: RankConfig | None = None,
    *,
    model: str | None = None,
    store: RunStore | None = None,
    run_id: str = "run",
    concurrency: int = 8,
    on_progress: Progress | None = None,
    context: str | None = None,
    examples: Sequence[Example | Mapping[str, Any]] | None = None,
    prompt: JudgePrompt | str | None = None,
) -> Ranking:
    """Rank ``items`` against ``rubric`` and return the finished ``Ranking``.

    ``judge`` is a name (as for ``rank``: a level, an OpenRouter model id, or a provider name with ``model=``),
    a ``Provider`` (a model backend), or a function ``fn(a, b, rubric)`` that gets the two ``Item`` objects in
    the order the library chose (``a`` is shown first) and returns ``"A"``, ``"B"``, a ``Verdict`` or a dict
    with ``winner``. Plain and ``async`` functions both work. A judge made here from a name is closed at the end.

    ``context`` (a brief shared by every comparison), ``examples`` (past judgements, ``Example`` or dicts) and
    each item's own ``context`` are shown to a model judge in their own blocks. ``prompt`` replaces the system
    prompt (a ``JudgePrompt``, or a template string for one). Whatever is customised, the library picks which
    item is shown first, parses the verdict, and runs the judge checks.

    If ``store`` already holds comparisons for ``run_id``, the run continues from them: a decided comparison
    is never judged again. They must have been made with the same rubric, prompt, judge, order mode and text
    cut (the run's fingerprint); otherwise ``RunError`` with ``code="state_mismatch"`` is raised before any
    call, and nothing is reused. ``concurrency`` caps judge calls in flight. ``on_progress(judged, planned)`` is
    called after each verdict. Raises ``RunError`` when the run cannot continue.
    """
    if isinstance(judge, str):
        provider: Any = make_judge(judge, model)
        try:
            return await run_ranking(items, rubric, provider, config, store=store, run_id=run_id,
                                     concurrency=concurrency, on_progress=on_progress, context=context,
                                     examples=examples, prompt=prompt)
        finally:
            await provider.close()
    provider = judge
    cfg = config or RankConfig()
    store = store or MemoryStore()
    item_list = list(items)
    check_items(item_list)
    if not as_text(rubric).strip():
        raise RunError("The rubric is empty: the judge would be asked to choose with no criteria.",
                       code="invalid_rubric", hint="Say in plain words what the judge should prefer.")
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise RunError("concurrency must be a whole number, 1 or more; got %r." % (concurrency,), code="invalid_setting")
    if isinstance(prompt, str):
        prompt = JudgePrompt(system=prompt)
    shown = jd.as_examples(examples)
    by_item = {it.id: it for it in item_list}
    fingerprint = jd.run_fingerprint(rubric, provider, cfg.both_orders, cfg.max_chars,
                                        system=prompt.render() if prompt else jd.SYSTEM_PROMPT,
                                        context=context, examples=shown)
    stale = [c for c in store.load(run_id) if c.fingerprint != fingerprint]
    if stale:
        raise RunError(
            "This run's saved verdicts were made with a different rubric, prompt, judge, order mode or text cut "
            "(%d of them), so they cannot be reused." % len(stale), code="state_mismatch",
            hint="Use a new state file or run id to start fresh, or go back to the settings the run was made with.")
    # Items removed or renamed since the run was saved: their pending comparisons are never judged, and their
    # verdicts are left out of the fit (sp-m1d.49).
    saved = store.load(run_id)
    gone = sorted({x for c in saved for x in (c.item_a, c.item_b)} - set(by_item))
    for c in saved:
        if c.status == "pending" and (c.item_a not in by_item or c.item_b not in by_item):
            c.status, c.error = "failed", REMOVED
            store.update(run_id, c)
    removed_note = None
    if gone:
        left_out = sum(c.item_a in gone or c.item_b in gone for c in saved)
        removed_note = ("%d %s from the saved run %s no longer in the set (%s); %s comparisons were left out."
                        % (len(gone), "item" if len(gone) == 1 else "items", "is" if len(gone) == 1 else "are",
                           ", ".join(gone[:5]) + (", ..." if len(gone) > 5 else ""),
                           "its %d" % left_out if len(gone) == 1 else "their %d" % left_out))
    if cfg.max_cost_usd is not None and (not _is_provider(provider) or getattr(provider, "reports_cost", None) is False):
        raise RunError(CAP_NOT_ENFORCEABLE, code="cap_not_enforceable", hint=CAP_HINT)
    semaphore = asyncio.Semaphore(concurrency)
    budget = asyncio.Condition()  # guards in_flight, so concurrent calls cannot jointly pass a cap
    in_flight = 0  # model calls reserved by comparisons under way
    note: str | None = None
    stopped_by: str | None = None
    max_tokens = getattr(provider, "max_tokens", None)
    halted = False  # a fatal error: calls waiting for their turn never start

    async def one(comp: Comparison) -> None:
        nonlocal in_flight
        async with semaphore:
            if halted:
                return
            async with budget:
                while True:
                    if cfg.max_cost_usd is not None and _unpriced(comparisons):
                        return  # a reply carried no price: the run stops below, before spending more
                    if affordable(comparisons, cfg, in_flight):
                        break
                    if not in_flight:
                        return  # the cap: next_action ends the run and says why
                    await budget.wait()
                # Reserve the re-ask too when the caps allow it, so a comparison never passes them.
                reserved = 1 + int(affordable(comparisons, cfg, in_flight + 1))
                in_flight += reserved
            try:
                await judge_one(comp, reserved)
            finally:
                async with budget:
                    in_flight -= reserved
                    budget.notify_all()

    async def judge_one(comp: Comparison, calls: int) -> None:
        nonlocal halted
        a, b = by_item[comp.item_a], by_item[comp.item_b]
        try:
            if _is_provider(provider):
                verdict = await jd.judge_pair(provider, rubric, a.text, b.text, cfg.max_chars,  # type: ignore[arg-type]
                                                 prompt=prompt, context=context, examples=shown,
                                                 context_a=a.context, context_b=b.context, max_calls=calls)
            else:
                verdict = await _call_function(provider, a, b, rubric)  # type: ignore[arg-type]
        except ProviderError as exc:
            jd.apply_error(comp, exc)
            store.update(run_id, comp)
            if exc.fatal:
                halted = True
                raise RunError(str(exc), code="judge_unavailable") from exc
            return
        jd.apply_verdict(comp, verdict, max_tokens)
        store.update(run_id, comp)
        if on_progress:
            done = [c for c in comparisons if c.status == "done"]
            on_progress(len(done), len(comparisons))

    while True:
        comparisons = store.load(run_id)
        action = next_action(comparisons, cfg, len(item_list), [it.id for it in item_list])
        if action.kind == "done":
            note, stopped_by = action.note, action.stopped_by
            break
        if action.kind == "plan":
            new, note = plan_round(item_list, comparisons, cfg, action.round)
            if not new:
                break
            for c in new:
                c.fingerprint = fingerprint
            store.add(run_id, new)
            continue
        by_id = {c.id: c for c in comparisons}
        batch = [by_id[c.id] for c in action.pending]
        tasks = [asyncio.ensure_future(one(c)) for c in batch]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for t in tasks:  # a fatal error or an interrupt: stop the round's other calls before raising
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        if cfg.max_cost_usd is not None and _unpriced(comparisons):
            raise RunError(CAP_NOT_ENFORCEABLE, code="cap_not_enforceable", hint=CAP_HINT)
        stop = _failing([c for c in comparisons if c.item_a in by_item and c.item_b in by_item])
        if stop:
            if not decided(comparisons):
                raise RunError(stop, code="judge_failing")
            note, stopped_by = stop, "failures"
            break
        retried = [c for c in batch if c.status == "pending" and c.attempts]
        if retried:  # failed calls go round again: give a rate limit or a passing fault time to clear first
            await asyncio.sleep(getattr(provider, "retry_pause", RETRY_PAUSE) * max(c.attempts for c in retried))

    comparisons = store.load(run_id)
    top_n = cfg.top_n
    res = results(item_list, comparisons, top_n=top_n, seed=cfg.seed, max_chars=cfg.max_chars or 0)
    summary = " ".join([report.summarize(res["leaderboard"], res["diagnostics"], top_n=top_n),
                        *report.shortfalls(res["leaderboard"], res["failed"], res["n_comparisons"], cfg.max_chars)])
    if note is None and top_n is not None and top_n < len(item_list):
        still = [r for r in res["leaderboard"] if r.get("p_top_n") is not None and SETTLED < r["p_top_n"] < 1 - SETTLED]
        if still:
            note = ("The top %d was not settled after %d rounds: %d items could still be in or out. Run again with "
                    "more rounds (and the same --state) to continue." % (top_n, cfg.rounds, len(still)))
    if removed_note:
        note = removed_note if note is None else "%s %s" % (note, removed_note)
    if res["truncated"]:
        warnings.warn("%d of %d items are longer than max_chars=%d and were judged on their first %d characters "
                      "(Ranking.truncated lists them); raise max_chars to read them in full."
                      % (len(res["truncated"]), len(item_list), cfg.max_chars, cfg.max_chars), stacklevel=2)
    saved = max(0, planned_calls(len(item_list), cfg) - len(comparisons))
    return Ranking(res["leaderboard"], res["diagnostics"], comparisons, note, spent(comparisons), summary,
                   res["interval"], saved, res["groups"], fingerprint, res["n_draws"], stopped_by, res["failed"],
                   res["truncated"], judge=judge_label(provider), config=cfg, rubric=as_text(rubric))


RETRY_PAUSE = 2.0  # seconds before failed calls are tried again, times the attempt (a provider's retry_pause overrides)
REMOVED = "An item of this comparison is no longer in the set, so it was not judged."
CAP_NOT_ENFORCEABLE = "This judge does not report prices, so a spend cap (max_cost_usd, --max-cost) cannot be enforced."
CAP_HINT = "Cap the run by calls instead: max_calls=N (--max-calls N). The estimate gives the number of calls."


def _unpriced(comparisons: list[Comparison]) -> bool:
    """Whether a reply came back without a price. A call that failed with no reply (a refusal, a timeout) says
    nothing about prices and was not billed, so it does not count."""
    return any(c.cost_usd is None and (c.raw is not None or c.prompt_tokens is not None
                                       or c.completion_tokens is not None) for c in comparisons)


FAIL_FAST = 5  # comparisons that fail for good, with no verdict yet in the run, before the run stops


def _failing(comparisons: list[Comparison]) -> str | None:
    """Why the run should stop because its judge is failing, or None. One refused or unreadable comparison costs
    only itself; the run stops when the first ``FAIL_FAST`` comparisons to end all failed (the judge is not
    working at all), or when every comparison of the latest round has ended failed (it stopped working)."""
    failed = [c for c in comparisons if c.status == "failed"]
    if not failed:
        return None
    last = failed[-1].error or "unknown error"
    if not decided(comparisons):
        if len(failed) >= FAIL_FAST or all(c.status == "failed" for c in comparisons):
            return "The first %d comparisons all failed, so the run stopped. Last error: %s" % (len(failed), last)
        return None
    latest = max(c.round for c in comparisons)
    this_round = [c for c in comparisons if c.round == latest]
    if len(this_round) >= 2 and all(c.status == "failed" for c in this_round):
        return ("Stopped after round %d: every comparison in it failed, so the judge seems to have stopped working. "
                "The ranking uses the verdicts made before it. Last error: %s" % (latest, last))
    return None


def _item_error(i: Any, d: Any) -> RunError:
    if isinstance(d, os.PathLike):
        return RunError("Item %s is a path (%s); read the files first and pass their texts, for example "
                        "{p.name: p.read_text() for p in paths}." % (i, d), code="invalid_items")
    return RunError("Item %s is a %s; give a text, an Item, or a dict with \"text\" (and optionally \"id\", "
                    "\"title\" and \"context\")." % (i, type(d).__name__), code="invalid_items")


def check_items(items: Sequence[Item]) -> None:
    """The checks every input shape gets, before any call: each item has text that is not only whitespace, and
    ids are unique. Raises ``RunError`` with ``code="invalid_items"``."""
    seen: set[str] = set()
    for it in items:
        if not isinstance(it.text, str):
            raise _item_error(it.id, it.text)
        if not it.text.strip():
            raise RunError("Item %s has no text." % it.id, code="invalid_items",
                           hint="Remove it, or give it the text to judge.")
        if it.id in seen:
            raise RunError("Item ids must be unique; %s appears twice." % it.id, code="invalid_items")
        seen.add(it.id)


def _as_items(docs: Mapping[str, str] | Sequence[str | Item | Mapping[str, Any]]) -> list[Item]:
    out: list[Item] = []
    if isinstance(docs, Mapping):
        for k, v in docs.items():
            if not isinstance(v, str):
                raise _item_error(k, v)
            out.append(Item(id=str(k), text=v, title=str(k)))
    else:
        for i, d in enumerate(docs):
            if isinstance(d, Item):
                out.append(d)
            elif isinstance(d, str):
                out.append(Item(id=str(i), text=d, title=d.strip().split("\n")[0][:80]))
            elif isinstance(d, Mapping) and isinstance(d.get("text"), str):
                out.append(Item(id=str(d.get("id", i)), text=d["text"], title=d.get("title"),
                                context=d.get("context")))
            else:
                raise _item_error(i, d)
    check_items(out)
    return out


def make_judge(judge: str, model: str | None = None) -> Provider:
    """A model judge from its name, the same names as the CLI's ``--judge``: a level (``"quick"``, ``"economy"``,
    ``"balanced"``, ``"thorough"``), an OpenRouter model id such as ``"anthropic/claude-haiku-5.5"``, or a
    provider name (``"mock"``, ``"claude_cli"``, ``"anthropic"``, ...) with ``model`` picking its model. A
    missing key or an unknown name is ``RunError`` (codes ``provider_unavailable``, ``invalid_judge``) with a hint."""
    from .cloud.judges import JudgeError, parse_judge

    try:
        spec = parse_judge(judge, model, local=True)
    except JudgeError as exc:
        raise RunError(str(exc), code="invalid_judge", hint=exc.hint) from exc
    kind, chosen = spec["provider"], spec["model"]
    if kind == "openrouter" and not chosen:
        chosen = DEFAULT_MODEL
    try:
        return make_provider({"provider": kind, "model": chosen})
    except ProviderError as exc:
        raise RunError(str(exc), code="provider_unavailable", hint=PROVIDER_HINTS.get(
            kind, "Use judge=\"mock\" to try it free.")) from exc


PROVIDER_HINTS = {
    "openrouter": "Set OPENROUTER_API_KEY (openrouter.ai/keys), or use judge=\"mock\" to try it free.",
    "anthropic": "Set ANTHROPIC_API_KEY, or use judge=\"mock\" to try it free.",
    "claude_cli": "Install Claude Code (the `claude` command) and log in, or use judge=\"mock\" to try it free.",
}


def judge_label(judge: Any) -> dict[str, Any]:
    """Which judge made a run's verdicts, as the API names it: ``{"provider", "model"}``."""
    if _is_provider(judge):
        return {"provider": str(getattr(judge, "name", type(judge).__name__)), "model": getattr(judge, "model", None)}
    return {"provider": "function", "model": getattr(judge, "__qualname__", repr(judge))}


async def arank(
    docs: Mapping[str, str] | Sequence[str | Item | Mapping[str, Any]],
    rubric: str | Rubric,
    *,
    judge: str | Provider | JudgeFunction = "quick",
    model: str | None = None,
    concurrency: int = 8,
    store: RunStore | None = None,
    run_id: str = "run",
    context: str | None = None,
    examples: Sequence[Example | Mapping[str, Any]] | None = None,
    prompt: JudgePrompt | str | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    **config: Any,
) -> Ranking:
    """``rank``, to ``await`` in async code: the same arguments, the same ``Ranking``.

    >>> ranking = await arank({"a.md": "...", "b.md": "..."}, "Which is clearer?", judge="mock")
    """
    cfg = RankConfig.from_dict(config)
    item_list = _as_items(docs)
    if len(item_list) < 2:
        raise RunError("A ranking needs at least two items; got %d." % len(item_list), code="too_few_items",
                       hint="Pass two or more documents.")
    return await run_ranking(item_list, rubric, judge, cfg, model=model, store=store, run_id=run_id,
                             concurrency=concurrency, on_progress=on_progress, context=context, examples=examples,
                             prompt=prompt)


def rank(
    docs: Mapping[str, str] | Sequence[str | Item | Mapping[str, Any]],
    rubric: str | Rubric,
    *,
    judge: str | Provider | JudgeFunction = "quick",
    model: str | None = None,
    concurrency: int = 8,
    store: RunStore | None = None,
    run_id: str = "run",
    context: str | None = None,
    examples: Sequence[Example | Mapping[str, Any]] | None = None,
    prompt: JudgePrompt | str | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    **config: Any,
) -> Ranking:
    """Rank documents against a rubric and return the ``Ranking``. Blocks until done.

    ``docs`` is a mapping of id to text, or a list of texts (ids are their positions), ``Item`` objects or
    dicts with ``text`` (and optionally ``id``, ``title`` and ``context``). ``rubric`` says in plain words what
    the judge should prefer: a string, or a ``Rubric`` (for example ``Rubric.load("rubric.md")``). Everything
    after ``rubric`` is a keyword.

    ``judge`` is a level (``"quick"``, the default, ``"economy"``, ``"balanced"``, ``"thorough"``), an
    OpenRouter model id such as ``"anthropic/claude-haiku-5.5"``, a provider name (``"mock"``, free;
    ``"claude_cli"``, ``"anthropic"``, ``"openai_compat"``, ...; ``model=`` then picks its model), a
    ``Provider``, or your own function ``fn(a, b, rubric)``, plain or ``async``, that returns ``"A"``, ``"B"``,
    a ``Verdict`` or a dict with ``winner`` (see ``make_judge``).

    Customising what a model judge is told, one step at a time: ``context`` (a brief shared by every
    comparison), ``examples`` (past judgements: ``Example`` objects or dicts with ``a``, ``b``, ``winner`` and
    optionally ``why``), each ``Item``'s own ``context``, and ``prompt`` (a ``JudgePrompt`` that replaces the
    system prompt). Other keyword arguments are ``RankConfig`` settings, such as ``rounds=8`` or ``top_n=10``;
    an unknown one raises ``ConfigError``. Pass a ``SQLiteStore`` to make the run resumable. Every error is a
    ``SupposingError`` with a ``code`` and, where there is something to do, a ``hint``.

    >>> ranking = rank({"a.md": "...", "b.md": "..."}, "Which is clearer?", judge="mock")

    ``on_progress(judged, planned)`` is called after each verdict, for a progress bar. Works in notebooks and
    inside a running event loop (the run then has a thread and a loop of its own); in async code you can also
    ``await arank(...)``, with the same arguments.
    """
    coro = arank(docs, rubric, judge=judge, model=model, concurrency=concurrency, store=store, run_id=run_id,
                 context=context, examples=examples, prompt=prompt, on_progress=on_progress, **config)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="supposing-rank") as pool:
        return pool.submit(asyncio.run, coro).result()
