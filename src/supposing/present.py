"""Results worded for agents and terminals, from the API's own objects.

The CLI, the stdio MCP server and the hosted MCP server all call these, so a run reads the same everywhere:
one sentence first, then the data. Everything here takes and returns plain dicts and strings; turning them
into an MCP tool result is the server's job.
"""
from __future__ import annotations

import math
from typing import Any

NOT_FOUND_HINT = ("Use the %s_id that rank_documents or compare_options returned. Runs and datasets are visible "
                  "only to the workspace that owns the API key, and in local mode only to this server process.")


# compare_options with 2 to 4 options: every pair is judged this many times (both orders, repeated rounds), and a
# winner is named only from head-to-head counts, never from the bootstrap ranges, which are not trustworthy at
# this size. 8 per pair: a winner needs 7 of 8 against every rival, which two equal options give 7.0% of the time
# (exact binomial, two-sided), and a judge that prefers the better option 9 times in 10 is found 81% of the time.
# The one place this number lives; both MCP servers use it.
COMPARE_VERDICTS_PER_PAIR = 8
COMPARE_FALSE_WINNER = 0.10  # the most often two equal options may be called a winner
COMPARE_SMALL = 4  # up to this many options, the head-to-head rule decides


def compare_settings(n_options: int, both_orders: bool = False) -> dict[str, Any]:
    """Round-robin settings for picking the best of ``n_options``. Up to ``COMPARE_SMALL`` options:
    ``COMPARE_VERDICTS_PER_PAIR`` verdicts per pair (both orders, repeated rounds). More: one round, both orders."""
    if n_options <= COMPARE_SMALL:
        return {"pairing": "round_robin", "rounds": COMPARE_VERDICTS_PER_PAIR // 2, "both_orders": True}
    return {"pairing": "round_robin", "rounds": 1, "both_orders": True}


def compare_calls(n_options: int, both_orders: bool = False) -> int:
    s = compare_settings(n_options, both_orders)
    return s["rounds"] * n_options * (n_options - 1) // 2 * (2 if s["both_orders"] else 1)


def _tail(m: int, k: int) -> float:
    """Two-sided chance that a judge with no preference gives one side k or more of m verdicts."""
    if m <= 0:
        return 1.0
    one = sum(math.comb(m, i) for i in range(k, m + 1)) / 2 ** m
    return min(1.0, 2 * one)


def wins_needed(m: int) -> int | None:
    """The fewest wins out of m verdicts that a judge with no preference reaches at most COMPARE_FALSE_WINNER of
    the time; None when no count is enough (too few verdicts)."""
    return next((w for w in range(m // 2 + 1, m + 1) if _tail(m, w) <= COMPARE_FALSE_WINNER), None)


def head_to_head(comparisons: list[dict[str, Any]], titles: dict[str, str]) -> dict[str, Any]:
    """The answer for 2 to 4 options, from pair records alone.

    ``comparisons`` are judge calls ({item_a, item_b, winner_item}); ``titles`` maps item ids to names. Returns
    ``{winner, line, records}``: ``winner`` is a title or None, ``line`` says it in counts, ``records`` is one
    ``{a, b, a_wins, b_wins}`` per pair."""
    ids = list(titles)
    rec: dict[tuple[str, str], list[int]] = {}
    for i, x in enumerate(ids):
        for y in ids[i + 1:]:
            rec[(x, y)] = [0, 0]
    for c in comparisons:
        w, a, b = c.get("winner_item"), str(c.get("item_a")), str(c.get("item_b"))
        key = (a, b) if (a, b) in rec else (b, a) if (b, a) in rec else None
        if key and w is not None:
            rec[key][0 if str(w) == key[0] else 1] += 1

    def record(x: str, y: str) -> tuple[int, int]:
        r = rec.get((x, y))
        return (r[0], r[1]) if r else (rec[(y, x)][1], rec[(y, x)][0])

    total = {x: sum(record(x, y)[0] for y in ids if y != x) for x in ids}
    leader = max(ids, key=lambda x: (total[x], -ids.index(x)))
    rivals = [y for y in ids if y != leader]
    against = [(y, *record(leader, y)) for y in rivals]
    records = [{"a": titles[x], "b": titles[y], "a_wins": r[0], "b_wins": r[1]} for (x, y), r in rec.items()]
    beat = [(y, w, w + lost) for y, w, lost in against
            if (need := wins_needed(w + lost)) is not None and w >= need]
    if against and len(beat) == len(against):
        line = "%s wins: the judge preferred it in %s." % (titles[leader], " and ".join(
            "%d of %d calls against %s" % (w, m, titles[y]) for y, w, m in beat))
        return {"winner": titles[leader], "line": line, "records": records}
    # No clear winner: name the closest rival and how often chance gives a lead that size.
    y, w, lost = min(against, key=lambda t: (t[1] - t[2], t[1] + t[2])) if against else (leader, 0, 0)
    m = w + lost
    if not m:
        line = "No clear winner yet: no verdicts."
    elif w == lost:
        line = "No clear winner: the judge did not separate %s and %s (%d of %d each). Show both." % (
            titles[leader], titles[y], w, m)
    else:
        p = _tail(m, w)
        odds = "about 1 time in %d" % round(1 / p) if p < 0.5 else "about half the time or more"
        line = ("No clear winner: the judge did not separate %s and %s (%s won %d of %d, which a judge with no "
                "preference gives %s). Show both." % (titles[leader], titles[y], titles[leader], w, m, odds))
    return {"winner": None, "line": line, "records": records}


def error_text(code: str, message: str, hint: str | None = None, details: list[dict[str, Any]] | None = None) -> str:
    """One line for the agent: what went wrong, the API's stable code, then what to do next, in MCP terms."""
    out = message.rstrip().rstrip(".") + "."
    fields = [d for d in details or [] if isinstance(d, dict) and d.get("field")]
    if fields and code == "invalid_request":
        out = "Invalid arguments: %s." % "; ".join("%s: %s" % (d["field"], d.get("message")) for d in fields)
        hint = "Fix those arguments and call again."
    elif code.endswith("_not_found") and code[:-10] in ("run", "dataset", "item", "comparison"):
        hint = NOT_FOUND_HINT % code[:-10]
    return "%s (code: %s)%s" % (out, code, " " + hint if hint else "")


def run_line(run: dict[str, Any]) -> str:
    """One sentence on where a run stands, from the API's Run object."""
    p = run.get("progress") or {}
    rid, status = run["id"], run["status"]
    counts = "%d of %s judge calls done, $%.4f spent" % (p.get("done", 0), run.get("planned_calls"),
                                                       float(p.get("cost_usd") or 0))
    if status == "queued":
        return "Run %s is queued; no judge calls have finished yet. Call get_run again in a few seconds." % rid
    if status == "running":
        return ("Run %s is running: round %d of %s, %s. get_results already shows a provisional ranking."
                % (rid, p.get("round", 0), (run.get(run["type"]) or {}).get("rounds"), counts))
    if status == "done":
        note = " %s" % run["note"] if run.get("note") else ""
        return "Run %s is done: %s.%s Call get_results(run_id) for the ranking." % (rid, counts, note)
    if status == "failed":
        return "Run %s failed: %s. Fix the cause and start a new run." % (rid, run.get("error") or "unknown error")
    return "Run %s was canceled after %s." % (rid, counts)


def results_payload(res: dict[str, Any], run: dict[str, Any], top: int, texts: dict[str, str] | None = None,
                    waited: int | None = None) -> tuple[str, dict[str, Any]]:
    """The API's Results object as-is (leaderboard cut to ``top`` rows), plus the Run and a reading guide.

    Returns the text line (the summary, plus what to do next while the run is going) and the data.
    """
    kind = res.get("type", "ranking")
    body = dict(res.get(kind) or {})
    board = body.get("leaderboard") or []
    rows = [dict(e, text=texts.get(str(e["item_id"]), "")[:200]) if texts is not None else e for e in board[:top]]
    diag = dict(body.get("diagnostics") or {})
    if isinstance(diag.get("upsets"), list):
        diag["upsets"] = diag["upsets"][:5]
    data = {k: v for k, v in res.items() if k != "summary"}
    data[kind] = {**body, "leaderboard": rows, "diagnostics": diag}
    data.update(n_items=len(board), run=run, how_to_read=(
        "rank_lo-rank_hi is the %s interval on rank: items whose intervals overlap may be tied. p_first is the "
        "chance the item is the best. open_end marks an item that won (high) or lost (low) every comparison: no "
        "verdict limits that end of its rating range. rating is on an "
        "Elo-like scale where only differences matter; wins and losses count decided judge calls; ties count calls where the judge would not choose, "
        "even when asked again, and give each item half a win."
        % body.get("interval", "90%")))
    text = res["summary"]
    if not res.get("final"):
        p = run.get("progress") or {}
        text += " Provisional: %d of %s judge calls done" % (p.get("done", 0), run.get("planned_calls"))
        text += ("%s; call get_results(run_id=%s) in a little while." % (
            " after %ds" % waited if waited is not None else "", run["id"]))
    return text, data


def _money(usd: float, exact: bool = False) -> str:
    if exact and usd < 0.1:
        return "$%.3f" % usd if round(usd, 3) == usd else "$%.4f" % usd
    return "$%.2f" % usd if usd >= 0.01 else "under $0.01"


def _duration(seconds: float) -> str:
    if seconds < 90:
        n = max(1, round(seconds))
        return "%d second%s" % (n, "" if n == 1 else "s")
    if seconds < 5400:
        return "%d minutes" % round(seconds / 60)
    return "%.1f hours" % (seconds / 3600)


def estimate_line(est: dict[str, Any]) -> str:
    """Items, calls, money and time in one line, from the API's Estimate object. The one wording for the CLI
    and both MCP servers: billed runs show the credit at the per-call price and tier."""
    lo, hi = est.get("min_calls"), est["max_calls"]
    calls = "%d judge calls" % hi if lo in (0, None, hi) else "%d to %d judge calls" % (lo, hi)
    top, low = est.get("est_cost_usd"), est.get("est_cost_usd_min")
    if top is None:
        cost = "cost unknown for this model"
    elif est.get("billed") and est.get("price_per_call_usd") is not None:
        cost = "up to %s of credit at %s a call (%s tier)" % (
            _money(top), _money(est["price_per_call_usd"], exact=True), est.get("price_tier") or "?")
    elif est.get("billed") and est.get("pricing") == "tokens":
        # Token pricing: model list price plus the usage fee; about the expected cost, at most the hold.
        about = est.get("est_cost_usd_expected")
        cost = "about %s, at most %s of credit with retries (model price + %d%%)" % (
            _money(about if about is not None else top), _money(top), round((est.get("usage_fee_pct") or 0) * 100))
    elif est.get("billed") and est.get("pricing") == "catalogue":
        # Catalogue pricing: the model's own price per token, fixed when the run starts; at most is the hold.
        about = est.get("est_cost_usd_expected")
        cost = "about %s, at most %s of credit (prices fixed for this run)" % (
            _money(about if about is not None else top), _money(top))
    elif top == 0:
        cost = "free"
    elif low is not None and _money(low) != _money(top):
        cost = "%s to %s" % (_money(low), _money(top))
    else:
        cost = "up to %s" % _money(top)
    line = "%d items, %s, %s" % (est["n_items"], calls, cost)
    if est.get("est_seconds"):
        line += ", about %s" % _duration(est["est_seconds"])
    return line
