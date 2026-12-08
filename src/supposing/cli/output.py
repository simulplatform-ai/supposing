"""Printing: JSON for programs on stdout, tables and progress for people, errors that say what to do next."""
from __future__ import annotations

import json
import sys
from typing import Any

# Exit codes. Documented in `supposing --help` and docs/cli.md; keep the three in step.
OK = 0
RUN_FAILED = 1  # the run finished but failed or was canceled, or an unexpected error
USAGE = 2  # bad arguments, or a folder with nothing to rank
AUTH = 3  # no API key, or the key was refused
NOT_FOUND = 4
REFUSED = 5  # the API refused the request (limits, provider unavailable, invalid input)
UNAVAILABLE = 6  # could not reach the API, or it failed
NEEDS_CONFIRMATION = 7  # a run would spend money and --yes was not given
NEEDS_CREDIT = 8  # the workspace's credit doesn't cover the run: top up, lower the cost, or rank on this machine
INTERRUPTED = 130

EXIT_CODES_HELP = """exit codes:
  0  success, also when --max-cost or --max-calls ended the run early (--json: run.stopped_by)
  1  the run finished but failed or was canceled, or an unexpected error (internal_error)
  2  usage error: bad arguments, or nothing to rank
  3  no API key, or the key was refused (run `supposing login`)
  4  not found
  5  the API refused the request (see the error code and hint)
  6  could not reach the API, or it failed; safe to retry
  7  the run would spend money: rerun with --yes to confirm
  8  not enough credit: `supposing billing topup`, or `supposing rank` on this machine with your own key
  130 interrupted (a cloud run keeps going; `supposing runs watch <id>`)"""


def plural(n: int, word: str) -> str:
    return "%d %s%s" % (n, word, "" if n == 1 else "s")


class CliError(Exception):
    def __init__(self, message: str, *, code: str, exit_code: int, hint: str | None = None,
                 extra: dict[str, Any] | None = None):
        super().__init__(message)
        self.message, self.code, self.exit_code, self.hint = message, code, exit_code, hint
        self.extra = extra or {}  # more fields for the JSON error, e.g. topup_url


def emit_json(data: Any) -> None:
    print(json.dumps(data, indent=2, default=str))


def info(msg: str = "") -> None:
    """For people only: goes to stderr, so stdout stays clean for pipes and --json."""
    print(msg, file=sys.stderr)


def error(err: CliError, as_json: bool) -> int:
    if as_json:
        emit_json({"error": {"code": err.code, "message": err.message, "hint": err.hint, **err.extra}})
    else:
        info("error: %s" % err.message)
        if err.hint:
            info("  %s" % err.hint)
        if err.extra.get("topup_command"):
            info("  Add credit now: %s" % err.extra["topup_command"])
        if err.extra.get("topup_url") and err.extra["topup_url"] not in (err.hint or ""):
            info("  Or open %s" % err.extra["topup_url"])
    return err.exit_code


class ProgressLine:
    """A one-line progress counter on stderr, redrawn in place on a terminal and silent otherwise."""

    def __init__(self) -> None:
        self.live = sys.stderr.isatty()
        self.shown = False

    def update(self, text: str) -> None:
        if self.live:
            print("\r\033[K" + text, end="", file=sys.stderr, flush=True)
            self.shown = True

    def end(self) -> None:
        if self.shown:
            print(file=sys.stderr)
            self.shown = False


def table(rows: list[list[str]], header: list[str], right: set[int] | None = None) -> str:
    right = right or set()
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]

    def line(r: list[str]) -> str:
        cells = [str(c).rjust(w) if i in right else str(c).ljust(w) for i, (c, w) in enumerate(zip(r, widths))]
        return "  ".join(cells).rstrip()

    return "\n".join([line(header), *(line(r) for r in rows)])


def _item_label(e: dict[str, Any]) -> str:
    """The title, and your id for the item when it says something the title doesn't; marked when the judge read
    only part of it."""
    title = str(e.get("title") or e["item_id"])
    sid = e.get("source_id")
    label = "%s [%s]" % (title, sid) if sid and sid != title and sid not in title else title
    if e.get("truncated"):
        label += " (read %s of %s characters)" % (f"{e.get('n_chars_read') or 0:,}", f"{e.get('n_chars') or 0:,}")
    return label


def score_range(e: dict[str, Any]) -> str:
    """A rating's interval in words a reader can use: an end that no verdict limits (an unbeaten or winless item,
    ``open_end``) is said as "or more" / "or less", and no number below 0 is printed."""
    lo, hi = max(0.0, float(e["rating_lo"])), float(e["rating_hi"])
    if e.get("open_end") == "high":
        return "%.0f or more" % lo
    if e.get("open_end") == "low":
        return "%.0f or less" % hi
    return "%.0f to %.0f" % (lo, hi)


def _head_to_head(board: list[dict[str, Any]]) -> str:
    """Two items: the record as a sentence, instead of a table of ranges."""
    a, b = board
    na, nb = _item_label(a), _item_label(b)
    wins, losses, ties = a.get("wins", 0), a.get("losses", 0), a.get("ties", 0)
    n = wins + losses + ties
    if not n:
        return "No verdict between %s and %s." % (na, nb)
    if wins == n:
        return "%s beat %s in %s." % (na, nb, "both orders" if n == 2 else "all %d comparisons" % n if n > 1
                                      else "their one comparison")
    if losses == n:
        return "%s beat %s in %s." % (nb, na, "both orders" if n == 2 else "all %d comparisons" % n if n > 1
                                      else "their one comparison")
    return "%s won %d and %s won %d of %d comparisons%s." % (na, wins, nb, losses, n,
                                                             ", %d tied" % ties if ties else "")


def _flagged(board: list[dict[str, Any]]) -> None:
    """Items that seem to speak to the judge: a text match, never part of a verdict, so read them first."""
    flagged = [e for e in board if e.get("addresses_judge")]
    for e in flagged[:5]:
        print("! %s may address the judge (%r): read it before trusting its place." % (_item_label(e),
                                                                                       e["addresses_judge"]))
    if len(flagged) > 5:
        print("! %d more items may address the judge (addresses_judge in --json)." % (len(flagged) - 5))


def print_results(res: dict[str, Any], scores: bool = False) -> None:
    """The human view of a Results body: the verdict sentence, then the leaderboard, then what intervals mean.
    ``scores`` adds the rating and its interval (``--scores``); the default table leads with places."""
    body = res.get(res.get("type") or "ranking") or {}
    board = body.get("leaderboard") or []
    print(res.get("summary") or "")
    if not board:
        return
    interval = body.get("interval") or "90%"
    print()
    if len(board) == 2 and not scores:
        print(_head_to_head(board))
        _flagged(board)
        return
    rows = []
    tied = any(e.get("ties") for e in board)
    for e in board:
        lo, hi = e.get("rank_lo", e["rank"]), e.get("rank_hi", e["rank"])
        record = "%d-%d" % (e.get("wins", 0), e.get("losses", 0)) + ("-%d" % e.get("ties", 0) if tied else "")
        row = [str(e["rank"]), str(lo) if lo == hi else "%d-%d" % (lo, hi)]
        if scores:
            row += ["%.0f" % max(0.0, float(e["rating"])), score_range(e)]
        rows.append(row + [record, _item_label(e)])
    header = ["rank", "could be"] + (["rating", interval + " interval"] if scores else [])
    text = table(rows, header + ["won-lost-tied" if tied else "won-lost", "item"], right={0, 2} if scores else {0})
    groups = body.get("groups") or []
    if len(groups) > 1:  # the engine's display groups (settled / close calls / out, or groups that stand apart)
        lines = text.split("\n")
        starts = {}
        index = {e["item_id"]: i for i, e in enumerate(board)}
        for g in groups:
            if g["item_ids"] and g["item_ids"][0] in index:
                starts[index[g["item_ids"][0]]] = g["label"]
        text = "\n".join([lines[0]] + [part for i, line in enumerate(lines[1:])
                                         for part in ((["", "-- %s" % starts[i]] if i else ["-- %s" % starts[i]]) if i in starts else []) + [line]])
    print(text)
    print()
    print("\"could be\" is the range of ranks each item holds with %s confidence. Items whose ranges overlap "
          "are not reliably different." % interval)
    if scores and any(e.get("open_end") for e in board):
        print("\"or more\" (\"or less\"): the item won (or lost) every comparison, so no verdict limits that end of "
              "its rating.")
    _flagged(board)
    diag = body.get("diagnostics") or {}
    reliability = diag.get("reliability") or {}
    if reliability.get("line"):  # the engine's graded judge checks, worded once for every surface
        if reliability["line"] not in (res.get("summary") or ""):  # the summary may already carry the warning
            print("Judge: %s" % reliability["line"])
        return
    checks = []
    if diag.get("order_consistency") is not None:
        checks.append("same winner in both orders %.0f%% of the time" % (100 * diag["order_consistency"]))
    if diag.get("first_position_win_rate") is not None:
        checks.append("item shown first won %.0f%%" % (100 * diag["first_position_win_rate"]))
    if checks:
        print("Judge checks: %s." % "; ".join(checks))
