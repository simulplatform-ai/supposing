"""Simulation results in words, for people (the CLI) and agents (the MCP tools): the sentence first, then each
caution once, then the numbers behind it. Pure functions over the result dict the hosted API returns
(``Simulation.result``)."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from ..cloud.sim import estimate_line, money_text
from .output import table


# Rounding as the API's sentences round, so a number printed here matches the one in the sentence beside it.
def half_away(x: float, digits: int = 0) -> float:
    """``x`` rounded half away from zero to ``digits`` decimals: 12.5 is 13, -5.5 is -6, 2.25 is 2.3. Never -0."""
    scale = 10 ** digits
    r = math.floor(abs(x) * scale + 0.5) / scale
    return -r if x < 0 and r else r


def fixed(x: float, digits: int = 1) -> str:
    """``x`` with ``digits`` decimals, rounded half away from zero ("%.1f" rounds 2.25 to 2.2; this gives 2.3)."""
    return "%.*f" % (digits, half_away(x, digits))


def percent(share: float) -> int:
    """A share as whole percent: 0.125 is 13."""
    return int(half_away(100 * share))


def whole_points(difference: float) -> int:
    """A difference between shares in whole points, from the unrounded difference."""
    return int(half_away(100 * difference))

__all__ = ["caution_lines", "chat_lines", "estimate_line", "pct", "result_lines", "status_line"]


def pct(x: Any) -> str:
    """0.585 as "59%", 0.125 as "13%" (half away from zero); None as "-"."""
    return "-" if x is None else "%d%%" % percent(float(x))


def _points(x: Any) -> str:
    """A difference of shares in points, signed: +12, -3, 0; rounded as the sentence rounds it."""
    if x is None:
        return ""
    n = whole_points(float(x))
    return "%+d" % n if n else "0"


def _span(r: Any) -> str:
    """A range of shares, [0.39, 0.44], as "39-44%"."""
    if not isinstance(r, Sequence) or len(r) != 2 or r[0] is None:
        return ""
    lo, hi = percent(float(r[0])), percent(float(r[1]))
    return "%d%%" % lo if lo == hi else "%d-%d%%" % (lo, hi)


def _quote(text: Any, n: int = 140) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= n else s[:n - 1].rstrip() + "…"


def caution_lines(result: Mapping[str, Any]) -> list[str]:
    """Each caution's text once, in the engine's order."""
    seen: set[str] = set()
    out = []
    for c in result.get("cautions") or []:
        text = str(c.get("text") or c.get("code") or "").strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


# --- ask and survey ------------------------------------------------------------------------------------------------
FLAGS = {"differs": "differs", "within_noise": "within noise"}


def _closed(q: Mapping[str, Any]) -> list[str]:
    options = [str(o) for o in q.get("options") or []]
    unreliable = q.get("segment_differences") == "unreliable"
    scale = q.get("type") == "scale"
    rows: list[list[str]] = []

    def row(label: str, cell: Mapping[str, Any] | None, flag: str = "") -> None:
        shares = (cell or {}).get("shares") or [None] * len(options)
        extra = [fixed(cell["mean"])] if scale and cell and cell.get("mean") is not None else ([""] if scale else [])
        rows.append([label, *[pct(s) for s in shares], *extra, flag])

    overall = q.get("overall")
    segments = q.get("segments") or []
    row("overall" if segments else "everyone", overall, "anchored" if q.get("anchor") else "")
    if q.get("undivided") and segments:
        row("asked as one group", q["undivided"])
    for s in segments:
        flag = "probably invented" if unreliable and s.get("flag") == "differs" else FLAGS.get(s.get("flag"), "")
        row("%s (%s)" % (s.get("name") or s.get("id"), pct(s.get("weight"))), s, flag)
    header = ["", *options, *(["mean"] if scale else []), ""]
    out = [str(q.get("text") or q.get("id")), _indent(table(rows, header, right=set(range(1, len(header) - 1))))]
    notes = []
    if q.get("noise") is not None and segments:
        notes.append("noise floor %s points" % percent(float(q["noise"])))
    panel = q.get("panel") or {}
    if panel.get("counts"):
        notes.append("panel count (voices, not shares): %s" % ", ".join(
            "%s (%d)" % (o, n) for o, n in zip(options, panel["counts"]) if n))
    if notes:
        line = "; ".join(notes)
        out.append("  " + line[:1].upper() + line[1:] + ".")
    out += _voices(q.get("voices") or [], 3, _segment_names(q))
    return out


def _short_who(who: Any, n: int = 48) -> str:
    """A persona as a byline: "Wendy, 34, a medical billing clerk in Columbus" from the longer description."""
    parts = [p.strip() for p in str(who or "").split(",") if p.strip()]
    out = ""
    for p in parts[:3]:
        nxt = "%s, %s" % (out, p) if out else p
        if out and len(nxt) > n:
            break
        out = nxt
    return out.rstrip(".")


def _segment_names(q: Mapping[str, Any]) -> dict[str, str]:
    return {str(s.get("id")): str(s.get("name") or s.get("id")) for s in q.get("segments") or [] if s.get("id")}


def _voices(voices: Sequence[Mapping[str, Any]], n: int, names: Mapping[str, str] | None = None) -> list[str]:
    out = []
    for v in voices[:n]:
        if not v.get("why") and not v.get("text"):
            continue
        seg = v.get("segment")
        who = ", ".join(str(x) for x in (_short_who(v.get("who")), (names or {}).get(str(seg), seg)) if x)
        answer = " (%s)" % v["answer"] if v.get("answer") not in (None, "") else ""
        out.append("  \"%s\" %s%s" % (_quote(v.get("why") or v.get("text")), who, answer))
    return out


def _themes(themes: Sequence[Mapping[str, Any]], n: int = 4) -> list[str]:
    out = []
    for t in themes[:n]:
        quote = next(iter(t.get("quotes") or []), None)
        line = "  %s (%s)" % (t.get("name"), t.get("count", len(t.get("quotes") or [])))
        if quote:
            line += ": \"%s\"" % _quote(quote.get("text"), 100)
        out.append(line)
    return out


def _open(q: Mapping[str, Any]) -> list[str]:
    out = [str(q.get("text") or q.get("id"))]
    out += _themes(q.get("themes") or []) or _voices(q.get("voices") or [], 4, _segment_names(q))
    return out


def _questions(result: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    for q in result.get("questions") or []:
        if out:
            out.append("")
        out += _open(q) if q.get("type") == "open" else _closed(q)
    return out


# --- experiment ----------------------------------------------------------------------------------------------------
def _money_int(x: Any) -> str:
    return "" if x is None else f"{float(x):,.0f}"


def _experiment(result: Mapping[str, Any]) -> list[str]:
    revenue = result.get("objective") == "revenue"
    success = result.get("success") or "yes"
    rows = []
    for s in result.get("scenarios") or []:
        vs = s.get("vs_reference") or {}
        diff = "%s %s" % (_points(vs.get("difference")), FLAGS.get(str(vs.get("flag")), "")) if vs else "reference"
        # One price ahead in both readings is still never named best (sp-9jln.110).
        mark = ("only one that could be best" if s.get("id") == result.get("leads_at_both") else
                "could be best" if s.get("could_be_best") else "")
        rows.append([str(s.get("name") or s.get("id")), pct(s.get("share")), _span(s.get("range")), diff.strip(),
                     *([_money_int(s.get("objective"))] if revenue else []), mark])
    per = result.get("per")
    header = ["", "say %s" % success, "range", "vs reference",
              *(["revenue" + (" per %s people" % f"{per:,}" if isinstance(per, (int, float)) else "")]
                if revenue else []), ""]
    return [_indent(table(rows, header, right={1, 2, 4} if revenue else {1, 2}))]


# --- reactions -----------------------------------------------------------------------------------------------------
def _reactions(result: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    for m in result.get("materials") or []:
        if out:
            out.append("")
        out.append(str(m.get("title") or m.get("id")))
        for q in m.get("questions") or []:
            if q.get("type") == "scale":
                means = [s for s in q.get("segments") or [] if s.get("mean") is not None]
                overall = q.get("overall") or {}
                mean = overall.get("mean")
                if mean is None and means:
                    mean = sum(float(s["mean"]) for s in means) / len(means)
                if mean is not None:
                    out.append("  %s: %s of %s (panel)" % (q.get("text") or q.get("id"), fixed(float(mean)),
                                                           q.get("max", 5)))
            elif q.get("type") == "open" and q.get("themes"):
                out.append("  %s" % (q.get("text") or q.get("id")))
                out += ["  " + line for line in _themes(q["themes"], 3)]
            elif q.get("type") in ("choice", "yes_no"):
                counts = (q.get("overall") or {}).get("counts") or q.get("counts") or []
                picked = ["%s %s" % (o, n) for o, n in zip(q.get("options") or [], counts) if n]
                if picked:
                    out.append("  %s: %s (panel count)" % (q.get("text") or q.get("id"), ", ".join(picked)))
    return out


# --- variants ------------------------------------------------------------------------------------------------------
def _variants(result: Mapping[str, Any]) -> list[str]:
    """The order from pairwise comparisons, beside the share choosing each first (overall and asked as one group),
    then each segment's first choice and the consistency checks."""
    ids = [str(i) for i in result.get("options") or []]

    def first(block: Any, vid: str) -> str:
        shares = (block or {}).get("shares") or []
        return pct(shares[ids.index(vid)]) if vid in ids and ids.index(vid) < len(shares) else ""

    texts: dict[str, str] = {}
    rows = []
    for v in result.get("ranking") or []:
        vid = str(v.get("id"))
        texts[vid] = str(v.get("text") or v.get("title") or vid)  # as the sentence names it: its words, else its title
        lo_hi = v.get("rank_range") or [v.get("rank"), v.get("rank")]
        rows.append([str(v.get("rank")), "%s-%s" % tuple(lo_hi) if lo_hi[0] != lo_hi[1] else str(lo_hi[0]),
                     "could be first" if v.get("could_be_first") else "", first(result.get("overall"), vid),
                     first(result.get("undivided"), vid), _quote(texts[vid], 70)])
    if not rows:
        return []
    out = [_indent(table(rows, ["rank", "could be", "", "first choice", "as one group", "variant"],
                         right={0, 3, 4}))]
    segs = [s for s in result.get("segments") or [] if s.get("top")]
    if segs:
        out.append("  Each segment's first choice (not verified):")
        for s in segs:
            top = str(s["top"])
            out.append("    %s (%s): \"%s\" %s%s" % (s.get("name") or s.get("id"), pct(s.get("weight")),
                                                 _quote(texts.get(top, top), 60), first(s, top),
                                                 ", %s" % FLAGS.get(str(s.get("flag")), s["flag"]) if s.get("flag")
                                                 else ""))
    line = (result.get("checks") or {}).get("line")
    if line:
        out.append("  " + str(line))
    return out


# --- population ----------------------------------------------------------------------------------------------------
def _population(result: Mapping[str, Any]) -> list[str]:
    pop = result.get("population") or {}
    segs = pop.get("segments") or []
    if not segs:
        return []
    total = sum(float(s.get("weight") or 1) for s in segs) or 1.0
    people: dict[str, list[str]] = {}
    for p in pop.get("personas") or []:
        people.setdefault(str(p.get("segment")), []).append(_short_who(p.get("name"), 30))
    rows = [[str(s.get("name") or s.get("id")), pct(float(s.get("weight") or 1) / total),
             _quote(s.get("description"), 60), _quote("; ".join(people.get(str(s.get("id")), [])), 60)]
            for s in segs]
    return [_indent(table(rows, ["segment", "share", "who they are", "personas"], right={1}))]


def _indent(text: str) -> str:
    return "\n".join("  " + line for line in text.splitlines())


def _count(x: Any) -> str:
    return f"{float(x):,.0f}"


def _market(r: Mapping[str, Any]) -> list[str]:
    """Customers per offer now and at the end of each scenario (mean, and the 10th to 90th percentile of the draws),
    the objective offer's share of customers, and which scenario wins how often."""
    scenarios = list(r.get("scenarios") or [])
    if not scenarios:
        return []
    names = r.get("names") or {}
    periods = int(r.get("periods") or len(scenarios[0]["series"][0]["customers"]["mean"]) - 1)
    period = str(r.get("period") or "period")
    ours = {o["id"] for o in ((r.get("model") or [{}])[0].get("offers") or []) if o.get("ours")}
    first = {x["offer"]: x for x in scenarios[0]["series"]}
    header = ["", "now"] + [str(sc.get("name") or sc["id"]) for sc in scenarios]
    rows = []
    for state in r.get("states") or list(first):
        label = str(names.get(state, state)) + (" (ours)" if state in ours else "")
        row = [label, _count(first[state]["customers"]["mean"][0])]
        for sc in scenarios:
            x = next(v for v in sc["series"] if v["offer"] == state)
            c = x["customers"]
            row.append("%s (%s-%s)" % (_count(c["mean"][-1]), _count(c["p10"][-1]), _count(c["p90"][-1])))
        rows.append(row)
    out = ["Customers after %d %ss: mean (10th to 90th percentile of the draws)" % (periods, period),
           _indent(table(rows, header, right=set(range(1, len(header)))))]
    goal = r.get("objective") or {}
    offer = goal.get("offer")
    shares = [(sc, sc.get("customer_share") or {}) for sc in scenarios]
    if offer and all(cs.get("mean") is not None for _, cs in shares):
        out.append("  %s's share of customers at the end: %s." % (names.get(offer, offer), "; ".join(
            "%s %s (%s)" % (sc.get("name") or sc["id"], pct(cs["mean"]), _span(cs.get("range"))) for sc, cs in shares)))
    half = r.get("half_effect") or {}
    halved = [(sc, ((half.get("objective") or {}).get(sc["id"]) or {}).get("customer_share") or {})
              for sc in scenarios]
    if offer and half and all(cs.get("mean") is not None for _, cs in halved):
        title = {sc["id"]: str(sc.get("name") or sc["id"]) for sc in scenarios}
        leader = half.get("leader")
        out.append("  With every difference from \"%s\" halved: %s; %s." % (
            title.get(half.get("reference"), half.get("reference")),
            "; ".join("%s %s (%s)" % (title[sc["id"]], pct(cs["mean"]), _span(cs.get("range"))) for sc, cs in halved),
            "%s leads" % title.get(leader, leader) if leader else "no scenario leads"))
    note = (r.get("simulated") or {}).get("note")
    if note:
        out.append("  " + str(note))
    return out


RENDER = {"market": _market, "survey": _questions, "experiment": _experiment, "reactions": _reactions,
          "variants": _variants, "population": _population}


def result_lines(result: Mapping[str, Any]) -> list[str]:
    """The numbers behind the sentence, for a person: per type, the shares by segment beside the undivided answer,
    scenarios against the reference, materials' panel readings, the order of variants. A type with no view here
    shows nothing more (its full result is in --json)."""
    render = RENDER.get(str(result.get("type")))
    try:
        return render(result) if render else []
    except (KeyError, TypeError, ValueError, IndexError):  # a result shape this view does not know: --json has it all
        return []


# --- chats ------------------------------------------------------------------------------------------------------------
LEAN_WORDS = {"yes": "leans yes", "no": "leans no", "split": "split", "unsure": "unsure"}


def lean_bar(share: Any, width: int = 10) -> str:
    """A lean as a bar, filled for yes. A lean from a handful of people is drawn, never quoted as a figure."""
    n = max(0, min(width, round(float(share or 0) * width)))
    return "\u2588" * n + "\u2591" * (width - n)


def chat_lines(msg: Mapping[str, Any]) -> list[str]:
    """A chat message's replies (the API's ChatMessage): on a yes/no message each segment's lean beside the whole
    population's, then each segment's people in their own words."""
    segs = list(msg.get("segments") or [])
    divided = len(segs) > 1
    out: list[str] = []
    if msg.get("yes_no"):
        rows = [("Everyone", msg["all"])] if msg.get("all") and divided else []
        rows += [("%s (%s)" % (s["name"], pct(s.get("weight"))) if divided else s["name"], s["lean"])
                 for s in segs if s.get("lean")]
        width = max((len(name) for name, _ in rows), default=0)
        out += ["  %s  %s  %s" % (name.ljust(width), lean_bar(lean.get("share")),
                                  LEAN_WORDS.get(str(lean.get("label")), str(lean.get("label"))))
                for name, lean in rows]
        if rows:
            out.append("")
    for s in segs:
        if s.get("status") != "done":
            out.append("%s: %s" % (s["name"], "no reply" if s.get("status") == "failed" else str(s.get("status"))))
            continue
        if divided:
            out += [""] if out and out[-1] else []
            out.append(s["name"])
        for p in s.get("people") or []:
            stance = " (%s)" % p["stance"] if p.get("stance") else ""
            out.append("  %s%s" % (_short_who(p.get("who"), 80), stance))
            out.append("    \u201c%s\u201d" % " ".join(str(p.get("says") or "").split()))
    return out


def status_line(sim: Mapping[str, Any]) -> str:
    """Where a cloud simulation stands, from the API's Simulation object."""
    calls = sim.get("calls") or {}
    spent = float((sim.get("cost_usd") or {}).get("spent") or 0)
    counts = "%d of %d calls done, %s" % (int(calls.get("done") or 0),
                                          max(int(calls.get("planned") or 0), int(calls.get("max") or 0)),
                                          "%s spent" % money_text(spent) if spent else "nothing spent yet")
    sid, status = sim.get("id"), sim.get("status")
    if status == "failed":
        err = sim.get("error") or {}
        return "Simulation %s failed: %s (code: %s)." % (sid, str(err.get("message") or "unknown error").rstrip("."),
                                                        err.get("code") or "error")
    if status == "canceled":
        return "Simulation %s was canceled after %s." % (sid, counts)
    if status == "done":
        return "Simulation %s is done: %s%s." % (sid, counts, " (stopped by its budget)" if sim.get("stopped_by")
                                                 else "")
    return "Simulation %s is %s: %s." % (sid, status, counts)
