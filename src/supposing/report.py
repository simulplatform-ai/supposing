"""Results in plain words: how far the judge can be trusted, and the verdict sentence.

Computed here once, so the command line, the API, the MCP tools and the web app all say the same thing.
"""
from __future__ import annotations

import bisect
from typing import Any, Literal

Grade = Literal["good", "caution", "poor"]


def _grade(good: bool, ok: bool) -> Grade:
    return "good" if good else "caution" if ok else "poor"


def _pct(x: float | None) -> str:
    return "-" if x is None else "%d%%" % round(100 * x)


def _said(check: dict[str, Any], bias: float | None) -> str:
    text = "%s %s" % (check["label"].lower(), check["shown"])
    # A position gap over 5 points that is graded good only because it is within chance on few verdicts.
    return text + " (too few verdicts to tell)" if check["key"] == "position" and (bias or 0) > 0.05 else text


def judge_checks(diagnostics: dict[str, Any]) -> dict[str, Any]:
    """Grade the judge from a run's diagnostics: ``{"grade", "line", "checks"}``.

    Each check has ``key``, ``label``, ``value`` (the number, or None when not measured yet), ``shown`` (the
    number as text), ``grade`` (``"good"``, ``"caution"``, ``"poor"`` or None), ``note`` (what the number
    means) and ``warning`` (one clause to say when the grade is poor). The ``ties`` check is present only when
    the judge called at least one comparison a tie, and comes first; the ``order`` check only when pairs were
    judged in both orders. ``grade`` is the worst graded check, and
    ``line`` says it in one plain sentence. Thresholds are rules of thumb, not statistical tests.
    """
    d = diagnostics
    order = d.get("order_consistency")
    first = d.get("first_position_win_rate")
    split = d.get("split_half_reliability")
    length = d.get("length_correlation")
    agreement = d.get("ranking_agreement")
    first_both = d.get("first_shown_won_both")
    second_both = d.get("second_shown_won_both")
    bias = None if first is None else abs(first - 0.5)
    # A gap from 50% that chance alone gives often is not graded: on 16 verdicts a fair judge is off by 25 points
    # one time in twenty. 1.96 and 2.58 standard errors are the 95% and 99% two-sided bounds.
    se = 0.5 / max(1, d.get("decided") or 0) ** 0.5

    checks = []
    ties, tie_rate = d.get("ties") or 0, d.get("tie_rate")
    if ties and tie_rate is not None:  # first: with many ties, "add rounds" (split-half) would be the wrong advice
        total = (d.get("decided") or 0) + ties
        checks.append({
            "key": "ties", "label": "Ties", "value": tie_rate, "shown": _pct(tie_rate),
            "grade": _grade(tie_rate < 0.10, tie_rate < 0.25),
            "note": "%d of %d comparisons came back as a tie after a second, forced-choice ask; each counts half a "
                    "win to both items. %d comparison%s needed the forced-choice ask." % (
                        ties, total, d.get("nudged") or 0, "" if (d.get("nudged") or 0) == 1 else "s"),
            "warning": "the judge would not choose in many comparisons, so the items may be near-identical or the "
                       "rubric gives it nothing to choose on"})
    if order is not None:  # only measured when each pair is judged in both orders
        order_note = "Across %d pairs. The rest flipped when the texts swapped places, and count as draws." % (
            d.get("pairs_both_orders") or 0)
        if first_both is not None and second_both is not None and order < 1:
            order_note += " In %s of pairs the first-shown text won both times; in %s the second-shown did." % (
                _pct(first_both), _pct(second_both))
        checks.append({"key": "order", "label": "Same winner in both orders", "value": order, "shown": _pct(order),
                       "grade": _grade(order >= 0.85, order >= 0.7), "note": order_note,
                       "warning": "the judge often changed its mind when the two texts swapped places"})
    checks += [
        {"key": "position", "label": "First-shown text wins", "value": first, "shown": _pct(first),
         "grade": None if bias is None else _grade(bias <= 0.05 or bias < 1.96 * se, bias <= 0.12 or bias < 2.58 * se),
         "note": "50% means no position bias. Each text is shown first about half the time, so the bias "
                 "cancels out of the ranking, but verdicts swayed by position carry less information.",
         "warning": "the judge strongly favoured whichever text it read %s" % (
             "first" if (first or 0.5) >= 0.5 else "second")},
        {"key": "split", "label": "Split-half reliability", "value": split,
         "shown": "-" if split is None else "%.2f" % split,
         "grade": None if split is None else _grade(split >= 0.8, split >= 0.6),
         "note": "Needs more comparisons." if split is None else
                 "Rank correlation between two rankings built from random halves of the comparisons. Low means: "
                 "add rounds.",
         "warning": "rankings built from two halves of the comparisons disagree, so more rounds would help"},
        {"key": "agreement", "label": "Verdicts the ranking explains", "value": agreement, "shown": _pct(agreement),
         "grade": None,
         "note": "Share of verdicts where the higher-rated item won. The rest are upsets: noise, or preferences "
                 "that don't fit one scale.",
         "warning": ""},
        {"key": "length", "label": "Length vs rating", "value": length,
         "shown": "-" if length is None else "%+.2f" % length,
         # With fewer than 10 items a strong rank correlation happens by chance too often to grade.
         "grade": None if length is None or (d.get("n_items") or 0) < 10 else _grade(abs(length) < 0.3,
                                                                                   abs(length) < 0.5),
         "note": "Rank correlation between word count and rating. A strong value may be real, or the judge "
                 "rewarding %s texts." % ("shorter" if (length or 0) < 0 else "longer"),
         "warning": "ratings follow length closely, which may mean the judge rewards %s texts" % (
             "shorter" if (length or 0) < 0 else "longer")},
    ]
    graded = [c for c in checks if c["grade"]]
    poor = [c for c in graded if c["grade"] == "poor"]
    caution = [c for c in graded if c["grade"] == "caution"]
    if not graded:
        grade, line = None, "Too few comparisons to check the judge yet."
    elif poor:
        grade = "poor"
        more = len(poor) - 1
        line = "Treat with care: %s (%s %s%s). Read some comparisons before relying on this ranking." % (
            poor[0]["warning"], poor[0]["label"].lower(), poor[0]["shown"],
            "" if not more else "; %d more check%s poor" % (more, " is" if more == 1 else "s are"))
    elif not any(c["key"] in ("order", "split") for c in graded):
        # "Consistent" needs a consistency check (both orders, or split halves); position and length are not one.
        grade = "caution" if caution else "good"
        line = "Too few comparisons to check the judge's consistency yet: %s." % ", ".join(
            _said(c, bias) for c in graded)
    elif caution:
        grade = "caution"
        line = "Mostly consistent, with %d caution%s: %s." % (
            len(caution), "" if len(caution) == 1 else "s", ", ".join(_said(c, bias) for c in caution))
    else:
        grade = "good"
        line = "The judge was consistent: %s." % ", ".join(_said(c, bias) for c in graded)
    return {"grade": grade, "line": line, "checks": checks}


FIRST = 0.975  # "ranks first" is said when the leader is the best in at least this share of the sampled rankings
AMONG = 0.99  # "the best could be any of the first k": the shortest lead of the shown order that holds the best
SPLIT = 0.975  # a line between two groups: every item above it outranks every item below it at least this often
MOSTLY_TIED = 0.05  # under this share of pairs in a sure order, the verdict is that the items are not separated
# From this many items, with fewer verdicts per item: the caution line. 100 since 2026-11-27 (was 200): in the full
# grid, ranges of the truly best items held the truth 84.0% of the time at 4 rounds on 100 items (cell core/n100-r4).
THIN_ITEMS, THIN_VERDICTS = 100, 6


def tiers(leaderboard: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split a best-first leaderboard into groups that stand apart.

    A new group starts after a row when every item down to it outranks every item below it in at least 97.5% of
    the sampled rankings (the row's ``p_split_below``). Rows without that chance (results computed before 0.5)
    are split where the rank ranges above end before the rank ranges below begin. Within a group the judge's
    verdicts do not settle the order.
    """
    n = len(leaderboard)
    out: list[list[dict[str, Any]]] = []
    if any(r.get("p_split_below") is not None for r in leaderboard) or n < 2:
        for i, row in enumerate(leaderboard):
            if not out or (leaderboard[i - 1].get("p_split_below") or 0) >= SPLIT:
                out.append([])
            out[-1].append(row)
        return out
    suffix_min = [0] * (n + 1)
    suffix_min[n] = n + 1
    for i in range(n - 1, -1, -1):
        suffix_min[i] = min(suffix_min[i + 1], leaderboard[i]["rank_lo"])
    top = 0
    for i, row in enumerate(leaderboard):
        if not out or top < suffix_min[i]:
            out.append([])
        out[-1].append(row)
        top = max(top, row["rank_hi"])
    return out


def lead_size(leaderboard: list[dict[str, Any]]) -> int | None:
    """How many places from the top it takes to hold the best item in at least 99% of the sampled rankings
    (each row's ``p_best_within``). None when the rows carry no chances."""
    for k, row in enumerate(leaderboard, 1):
        p = row.get("p_best_within")
        if p is None:
            return None
        if p >= AMONG:
            return k
    return len(leaderboard) or None


IN, OUT = 0.95, 0.05  # top-N: an item is "likely in" at a chance of >= 95% and "out" at <= 5%


def display_groups(leaderboard: list[dict[str, Any]], top_n: int | None = None, live: bool = False
                   ) -> list[dict[str, Any]]:
    """The leaderboard in display groups, best first: ``[{key, label, tier, close, item_ids}]``.

    Top-N runs (``top_n`` below the item count, with ``p_top_n`` on every row) get at most three groups, in
    rank order. **Likely in** (key ``settled``) is the leading run of items whose chance of a top-N place is at
    least 95%, at most N of them. **Close calls** runs from there to the last item whose chance is above 5%.
    Everything below is one **out** group. Labels read "2 likely in the top 5",
    "3 places left · 5 contenders" and "33 out".

    Full rankings get one group per tier (``tiers``): a new group starts where every item above outranks every
    item below in at least 97.5% of the sampled rankings. A set the judge cannot separate is honestly one group.

    ``tier`` is a colour step from 1 (best) to 4; ``close`` marks the contested group.

    ``live=True`` is for a run still going, whose groups will change: a full ranking gets at most three groups,
    "1st so far" (or "Top 2 so far" when the judge cannot yet separate them), "Close behind" (the next tier)
    and "Still sorting" (every tier below, as one group); a top-N run's labels become "2 in the top 5 so far",
    "Close behind" and "Still sorting". Keys and tiers are those of the finished groups.
    """
    n = len(leaderboard)
    if not n:
        return []
    if top_n and top_n < n and all(r.get("p_top_n") is not None for r in leaderboard):
        # Likely in: the leading run of items at 95% or more, never more than N of them (with near-ties at the
        # cut, N + 1 items can each be at 95%). Close calls run from there to the last item above 5%.
        start = min(top_n, next((i for i, r in enumerate(leaderboard) if r["p_top_n"] < IN), n))
        end = max([start] + [i + 1 for i, r in enumerate(leaderboard) if r["p_top_n"] > OUT])
        settled, close, out = leaderboard[:start], leaderboard[start:end], leaderboard[end:]
        left = max(0, top_n - len(settled))
        groups = [
            ("settled", "%d in the top %d so far" % (len(settled), top_n) if live else
             "%d likely in the top %d" % (len(settled), top_n), 1, False, settled),
            ("close", "Close behind" if live else ("%d place%s left · " % (left, "" if left == 1 else "s") if left
                                                    else "") + "%d contender%s" % (
                len(close), "" if len(close) == 1 else "s"), 2, True, close),
            ("out", "Still sorting" if live else "%d out" % len(out), 3, False, out),
        ]
    else:
        found = tiers(leaderboard)
        if live and len(found) > 3:
            found = found[:2] + [[r for rows in found[2:] for r in rows]]
        k = len(found)
        groups = []
        for i, rows in enumerate(found):
            lo, hi = rows[0]["rank"], rows[-1]["rank"]
            if live:
                label = (("1st so far" if len(rows) == 1 else "Top %d so far" % len(rows)) if i == 0 else
                         "Close behind" if i == 1 else "Still sorting")
            else:
                label = "Rank %d" % lo if lo == hi else "Ranks %d-%d" % (lo, hi)
            groups.append(("tier-%d" % (i + 1), label, 2 if k == 1 else 1 + round(3 * i / (k - 1)), False, rows))
    return [{"key": key, "label": label, "tier": tier, "close": close, "item_ids": [r["item_id"] for r in rows]}
            for key, label, tier, close, rows in groups if rows]


def _name(row: dict[str, Any]) -> str:
    return str(row.get("title") or row["item_id"])


def _names(rows: list[dict[str, Any]]) -> str:
    names = [_name(r) for r in rows]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def summarize(leaderboard: list[dict[str, Any]], diagnostics: dict[str, Any], final: bool = True,
              top_n: int | None = None, caution: bool = True) -> str:
    """The verdict in plain words, for showing above the leaderboard.

    Says how sure the ranking is without bare percentages: who is first and how many items could be the best,
    or for a top-N run which items are likely in; then how many groups stand apart. ``final=False`` prefixes
    "So far,". With ``caution`` it adds the judge warning when a judge check is poor
    (``diagnostics["reliability"]["line"]``): tight ranges from an inconsistent judge are not trustworthy.
    Every bar a sentence rests on is a constant of this module; ``docs/concepts/intervals.md`` has how often each
    sentence was wrong in simulated runs.
    """
    ties = diagnostics.get("ties") or 0
    if not leaderboard or not (diagnostics.get("decided") or ties):
        return "No calls have been decided yet, so there is no ranking."
    if not diagnostics.get("decided"):
        return ("The judge called every comparison a tie, so there is no ranking: the items may be near-identical "
                "under this rubric.")
    n = len(leaderboard)
    groups = tiers(leaderboard)
    top = leaderboard[0]
    reliability = diagnostics.get("reliability") or judge_checks(diagnostics)
    trusted = reliability["grade"] != "poor"  # the ranges measure the judge's consistency, not its quality
    phrase = True  # the sentence starts with our words, not an item's name
    ordered = diagnostics.get("pairs_ordered")
    if ordered is None:  # results computed before 0.5: a pair is ordered when its rank ranges do not overlap
        los = sorted(r["rank_lo"] for r in leaderboard)
        ordered = sum(n - bisect.bisect_right(los, r["rank_hi"]) for r in leaderboard) / max(1.0, n * (n - 1) / 2)
    shown_groups = display_groups(leaderboard, top_n)
    by_key = {g["key"]: g for g in shown_groups}
    top_n_run = top_n is not None and not shown_groups[0]["key"].startswith("tier-")
    if top_n_run and top_n:  # say exactly what the groups say
        settled = by_key.get("settled", {}).get("item_ids", [])
        contenders = len(by_key.get("close", {}).get("item_ids", []))
        rows = {r["item_id"]: r for r in leaderboard}
        if not contenders and len(settled) >= top_n:
            shown = _names([rows[i] for i in settled[:top_n]]) if top_n <= 5 else "the first %d below" % top_n
            sentence = "The top %d are likely %s." % (top_n, shown)
        elif not settled:
            sentence = "No item is likely in the top %d yet; %d items are contesting the places." % (
                top_n, contenders)
        else:
            left = top_n - len(settled)
            sentence = "%d item%s likely in the top %d; %d item%s %s." % (
                len(settled), " is" if len(settled) == 1 else "s are", top_n, contenders,
                " is" if contenders == 1 else "s are",
                "still contesting a place" if left < 1 else "contesting the last %s" % (
                    "place" if left == 1 else "%d places" % left))
    else:
        lead, p_first = lead_size(leaderboard), top.get("p_first")
        if lead is None or p_first is None:  # results computed before 0.5: only the rank ranges to go on
            lead, sure = sum(r["rank_lo"] == 1 for r in leaderboard), top["rank_hi"] == 1
        else:
            sure = p_first >= FIRST
        tied = n > 2 and ordered < MOSTLY_TIED
        tie_check = next((c for c in reliability["checks"] if c["key"] == "ties"), None)
        advice = ("It called %s of comparisons a tie. Sharpen the rubric or use a stronger judge; more rounds will "
                  "not help." % tie_check["shown"] if tie_check and tie_check["grade"] == "poor" else
                  "Add rounds or sharpen the rubric.")
        if tied and not sure:
            sentence = "The judge can't reliably separate most of these items. " + advice
        else:
            phrase = False
            sentence = "%s ranks first." % _name(top) if sure else (
                "%s ranks first, but the best could be any of the first %d." % (_name(top), max(lead, 2)))
            if len(groups) > 1:
                sentence += " %d groups stand apart." % len(groups)
            if tied:  # one item far ahead of a long list that is otherwise not separated
                sentence += " The judge can't reliably separate most of the other items. " + advice
    few = sum(1 for r in leaderboard if r.get("few_verdicts"))
    if few and few < n:
        sentence += " %d item%s too few verdicts to place yet." % (few, " has" if few == 1 else "s have")
    per_item = 2.0 * ((diagnostics.get("decided") or 0) + ties) / n
    if n >= THIN_ITEMS and per_item < THIN_VERDICTS:
        sentence += (" With about %d verdicts per item across %d items, the ranges of the items at the top and the "
                     "bottom are too narrow; add rounds before relying on them." % (round(per_item), n))
    if not final:
        sentence = "So far, " + (sentence[0].lower() + sentence[1:] if phrase else sentence)
    if caution and not trusted:
        sentence += " " + reliability["line"]
    return sentence


FAILED_WARN = 0.05  # a share of failed comparisons above this is said in the summary


def shortfalls(leaderboard: list[dict[str, Any]], failed: int = 0, n_comparisons: int = 0,
               max_chars: int | None = None) -> list[str]:
    """Sentences for what made a result weaker than asked for, to show with the verdict: documents the judge read
    only in part (rows with ``truncated``), and comparisons that failed (when more than ``FAILED_WARN`` of them).
    Empty when there is nothing to say."""
    out = []
    cut = [r for r in leaderboard if r.get("truncated")]
    if cut:
        longest = max(cut, key=lambda r: r.get("n_chars") or 0)
        out.append("%s longer than %s characters, so the judge read %s only up to there (longest: %s, %s "
                   "characters)." % (_count(len(cut), "document was", "documents were"), f"{max_chars or 0:,}",
                                     "it" if len(cut) == 1 else "them", _name(longest), f"{longest.get('n_chars') or 0:,}"))
    if failed and n_comparisons and failed > FAILED_WARN * n_comparisons:
        out.append("%d of %d comparisons failed and are left out, so the ranking rests on fewer verdicts than "
                   "planned." % (failed, n_comparisons))
    return out


def _count(n: int, one: str, many: str) -> str:
    return "1 %s" % one if n == 1 else "%d %s" % (n, many)
