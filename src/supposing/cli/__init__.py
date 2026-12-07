"""The ``supposing`` command. ``supposing rank`` runs on this machine; ``supposing run`` runs in the cloud. Both
take the same flags and print the same result shape. Every command takes ``--json``."""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import textwrap
import time
from collections.abc import Callable
from pathlib import Path
from typing import NoReturn

from .. import __version__
from ..cloud import JUDGE_HELP, CloudError
from ..rubric import Rubric
from . import billing, cloud, local, sim, telemetry
from .output import (
    AUTH,
    EXIT_CODES_HELP,
    INTERRUPTED,
    NEEDS_CREDIT,
    NOT_FOUND,
    OK,
    REFUSED,
    RUN_FAILED,
    UNAVAILABLE,
    USAGE,
    CliError,
    emit_json,
    error,
)

Handler = Callable[[argparse.Namespace], int]


class Parser(argparse.ArgumentParser):
    """argparse, except that with --json anywhere on the line a usage error is the usual JSON error object."""

    json_errors = False

    def error(self, message: str) -> NoReturn:
        if Parser.json_errors:
            raise CliError(message[0].upper() + message[1:] + ".", code="usage", exit_code=USAGE,
                           hint="See `%s --help`." % self.prog)
        super().error(message)


def _rubric(value: str) -> str | Rubric:
    """A rubric in plain words, or the path of a .md or .txt file that holds one."""
    path = Path(value)
    if path.suffix.lower() in (".md", ".txt") and "\n" not in value:
        try:
            return Rubric.load(path)
        except OSError as exc:
            raise argparse.ArgumentTypeError(
                "can't read the rubric file %s (%s). Create it, or pass the rubric in quotes: --rubric \"Which is "
                "clearer?\"" % (value, exc.strerror)) from exc
        except ValueError as exc:
            raise argparse.ArgumentTypeError("%s is not a valid rubric: %s" % (value, exc)) from exc
    if not value.strip():
        raise argparse.ArgumentTypeError("the rubric is empty: say in plain words what the judge should prefer")
    return value


def positive_int(value: str) -> int:
    """A whole number of 1 or more, refused rather than clamped (0 or -5 are errors, not "1")."""
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("%r is not a whole number" % value) from None
    if n < 1:
        raise argparse.ArgumentTypeError("must be 1 or more, not %d" % n)
    return n


def positive_float(value: str) -> float:
    """A number above 0 (a spend cap of 0 or less would stop at once, or mean nothing)."""
    try:
        x = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("%r is not a number" % value) from None
    if not math.isfinite(x) or x <= 0:
        raise argparse.ArgumentTypeError("must be a number above 0, not %s" % value)
    return x


def max_chars_arg(value: str) -> int | str:
    """--max-chars: N of 1 or more, or "none" to read every item in full."""
    return "none" if value.strip().lower() == "none" else positive_int(value)


def _source_flags(p: argparse.ArgumentParser) -> None:
    """For a JSONL, JSON or CSV file: which fields make each item. Names match the API's import."""
    g = p.add_argument_group("reading a JSONL, JSON, CSV or XLSX file (one item per row)")
    g.add_argument("--text-field", dest="text_fields", action="append", metavar="FIELD",
                   help="the field with the text; repeat to join several, each under a heading (default: a field "
                   "named text, output, response, answer or content)")
    g.add_argument("--id-field", metavar="FIELD", help="each row's id, kept in every output (default: a field named "
                   "id, else the row number)")
    g.add_argument("--title-field", metavar="FIELD", help="the title to show (default: the id)")
    g.add_argument("--metadata-field", dest="metadata_fields", action="append", metavar="FIELD",
                   help="keep this field on the item but never show it to the judge; repeatable")
    g.add_argument("--sheet", help="for an .xlsx workbook: the sheet to read (default: the first with data)")


def _run_flags(p: argparse.ArgumentParser, sample_ok: bool = False) -> None:
    """Flags shared by `rank` (local) and `run` (cloud)."""
    p.add_argument("--rubric", type=_rubric, required=not sample_ok,
                   help="what the judge should prefer, in plain words, or the path of a .md or .txt file")
    p.add_argument("--judge", help=JUDGE_HELP[:-2] + "), and for `rank` anthropic and openai_compat (with --model)")
    p.add_argument("--model", help="the model of a claude_cli, anthropic or openai_compat judge, e.g. sonnet")
    g = p.add_argument_group("telling the judge more (supposing rank; each is optional)")
    g.add_argument("--context", metavar="TEXT|FILE", help="a brief every comparison sees, after the rubric: who the "
                   "audience is, the situation, what was asked. Text, or a .md or .txt file")
    g.add_argument("--examples", metavar="FILE.jsonl", help="past judgements to follow, one per line: "
                   "{\"a\": ..., \"b\": ..., \"winner\": \"A\" or \"B\", \"why\": ...}")
    g.add_argument("--system", metavar="FILE", help="your own system prompt, a .md or .txt template that keeps "
                   "{output_format} (and {rules}, the built-in guard against instructions inside documents)")
    p.add_argument("--rounds", type=positive_int, help="opponents per item (default 8); more rounds, tighter intervals")
    p.add_argument("--top-n", type=positive_int, help="only settle the top N, spending fewer calls on the rest")
    p.add_argument("--both-orders", action="store_true", help="judge every pair twice, once in each order. Twice "
                   "the cost; adds the order check")
    p.add_argument("--pairing", choices=["swiss", "random", "round_robin"],
                   help="who meets whom: swiss (default) pairs items of similar rating, random any two, round_robin "
                   "every pair (small sets; not with --top-n)")
    p.add_argument("--max-chars", type=max_chars_arg, metavar="N|none", help="cut items longer than N characters "
                   "before judging (default 60,000); none reads every item in full")
    p.add_argument("--max-cost", type=positive_float, metavar="USD", help="hard spend cap: no judge call starts that could take the cost past USD (judges that report a price: OpenRouter, mock; else use --max-calls)")
    p.add_argument("--max-calls", type=positive_int, metavar="N", help="hard cap on judge calls, for any judge, priced or not "
                   "(claude_cli, a local model): no call starts past N, and the run says the cap ended it")
    p.add_argument("--seed", type=int, help="pairing and the sampling behind the ranges follow this number "
                   "(default 0); same seed, same data and same verdicts give the same run")
    p.add_argument("-y", "--yes", action="store_true", help="start without asking, even if it costs money")
    p.add_argument("--dry-run", action="store_true", help="show the estimate and stop")
    p.add_argument("--with-comparisons", action="store_true", help="also show every judge call with the judge's "
                   "reasoning: after the ranking, or as \"comparisons\" in --json")
    p.add_argument("--scores", action="store_true", help="also show each item's rating and its 90%% interval "
                   "(always in --json)")


def build_parser() -> argparse.ArgumentParser:
    common = Parser(add_help=False)
    common.add_argument("--json", action="store_true", help="print JSON on stdout (errors too)")
    common.add_argument("--api-url", help="API base URL (default: SUPPOSING_API_URL, the saved login, or "
                        "https://api.supposing.app)")

    parser = Parser(
        prog="supposing", formatter_class=argparse.RawDescriptionHelpFormatter,
        usage="supposing [-h] [--version] command ...",
        epilog="quick start:\n  supposing rank ./docs --rubric \"Which is clearest?\" --judge mock\n"
               "  supposing login\n  supposing run ./docs --rubric \"Which is clearest?\"\n"
               "  supposing ask 'Would you pay $9 a month for this?'\n\n" + EXIT_CODES_HELP
               + "\n\nquestions: ask on Discord, https://discord.gg/PJQGNPXCZ6")
    parser.add_argument("--version", action="version", version="supposing %s" % __version__)
    sub = parser.add_subparsers(dest="command", required=True, metavar="command", help=argparse.SUPPRESS)

    def add(name: str, handler: Handler, help: str, parent=sub) -> argparse.ArgumentParser:
        p = parent.add_parser(name, help=help, description=help, parents=[common])
        p.set_defaults(handler=handler)
        return p

    r = add("rank", local.rank, "rank a folder of documents, or the rows of a JSONL or CSV file, on this machine")
    r.add_argument("folder", type=Path, metavar="source", nargs="?",
                   help="a folder of .md, .txt and .html files (one document each), or a .jsonl, .json or .csv file "
                   "(one item per row)")
    r.add_argument("--sample", metavar="ID", help="rank a built-in sample instead (see `supposing samples`); its own "
                   "rubric is used unless you pass --rubric")
    _run_flags(r, sample_ok=True)
    _source_flags(r)
    r.add_argument("--base-url", help="for openai_compat, e.g. http://localhost:11434/v1")
    r.add_argument("--concurrency", type=positive_int, default=8, help="judge calls at once (default 8)")
    r.add_argument("--max-tokens", type=positive_int, metavar="N", help="the longest reply the judge may write, in tokens "
                   "(default 2000; raise it for a reasoning model whose replies are cut off)")
    r.add_argument("--state", type=Path, help="SQLite file to save progress in; rerun with it to resume")

    r = add("run", cloud.run, "rank a folder or an uploaded dataset in the cloud")
    r.add_argument("source", help="a folder or a .jsonl, .json or .csv file to upload, or the id of a dataset "
                   "already uploaded")
    _run_flags(r)
    _source_flags(r)
    r.add_argument("--name", help="name for the run")
    r.add_argument("--redact", action="store_true", help="remove names, emails and phone numbers from what the judge "
                   "reads (a folder of documents; for a spreadsheet, put those columns in --metadata-field)")
    r.add_argument("--detach", action="store_true", help="start the run and print it, without waiting")

    r = add("login", cloud.login, "save an API key for this machine (create one in the web app under Developers)")
    r.add_argument("--api-key", help="the key; if left out, it is read from stdin or asked for")
    add("logout", cloud.logout, "forget the saved API key")
    add("whoami", cloud.whoami, "show which workspace the API key belongs to")

    ds = sub.add_parser("datasets", help="upload and manage datasets").add_subparsers(
        dest="sub", required=True, metavar="command")
    r = add("push", cloud.datasets_push, "upload a folder (one item per file) or a JSONL, JSON or CSV file (one item "
            "per row) as a new dataset", ds)
    r.add_argument("folder", type=Path, metavar="source")
    r.add_argument("--name", help="dataset name (default: the folder's or file's name)")
    r.add_argument("--redact", action="store_true", help="remove names, emails and phone numbers from what the judge "
                   "reads (a folder of documents; for a spreadsheet, put those columns in --metadata-field)")
    _source_flags(r)
    r = add("list", cloud.datasets_list, "list datasets, newest first", ds)
    r.add_argument("--limit", type=int, default=50)
    r = add("get", cloud.datasets_get, "show a dataset and its items", ds)
    r.add_argument("dataset_id")
    r = add("delete", cloud.datasets_delete, "delete a dataset and its runs", ds)
    r.add_argument("dataset_id")

    runs = sub.add_parser("runs", help="list, watch and cancel runs").add_subparsers(
        dest="sub", required=True, metavar="command")
    r = add("list", cloud.runs_list, "list runs, newest first", runs)
    r.add_argument("--dataset", dest="dataset_id")
    r.add_argument("--limit", type=int, default=20)
    r = add("get", cloud.runs_get, "show a run's status and progress", runs)
    r.add_argument("run_id")
    r = add("watch", cloud.runs_watch, "follow a run until it finishes, then print its results", runs)
    r.add_argument("run_id")
    r = add("cancel", cloud.runs_cancel, "stop a run; calls already made are kept", runs)
    r.add_argument("run_id")

    r = add("results", cloud.results, "print a run's results: the verdict, then the leaderboard")
    r.add_argument("run_id")
    r.add_argument("--scores", action="store_true", help="also show each item's rating and its 90%% interval")
    # `supposing billing` alone shows the balance; its subcommands do the rest.
    bl = add("billing", billing.show, "plan, usage against its limits, credit balance, ledger and top-ups").add_subparsers(
        dest="sub", required=False, metavar="command")
    r = add("ledger", billing.ledger, "every credit movement, newest first", bl)
    r.add_argument("--limit", type=int, default=30)
    r = add("topup", billing.topup, "print a payment page for adding credit (nothing is charged until you pay)", bl)
    r.add_argument("amount", type=billing.check_amount, help="whole US dollars, e.g. 10")
    add("portal", billing.portal, "print a link to receipts, payment details and managing the Subscription", bl)
    add("subscribe", billing.subscribe, "print a payment page for the Subscription (nothing is charged until you pay)",
        bl)
    r = add("models", cloud.models, "the judges to pick from: the levels (economy, quick, balanced, thorough), then other models")
    r.add_argument("--dataset", dest="dataset_id", help="price each judge for a run on this dataset")
    r.add_argument("--search", metavar="WORDS", help="only models whose id or name has these words")
    g = r.add_mutually_exclusive_group()
    g.add_argument("--zdr", action="store_true", help="only models whose provider keeps no data")
    g.add_argument("--cheapest", action="store_true", help="cheapest first")
    r.add_argument("--rounds", type=positive_int, help="price for this many rounds (default 8)")
    r.add_argument("--top-n", type=positive_int, help="price for a top-N run")
    r.add_argument("--both-orders", action="store_true", help="price for judging every pair twice")
    r.add_argument("--limit", type=int, default=50)
    add("pricing", billing.pricing, "what billed runs cost: each model's price per million tokens (no login needed)")
    add("samples", local.samples, "the built-in sample datasets, for trying a ranking with no files of your own")
    add("usage", billing.usage, "this month's runs, judge calls and spend, and the credit balance")

    r = add("comparisons", cloud.comparisons, "list a run's judge calls, with each verdict's reasoning: a cloud run "
            "by its id, or a local run from its --state file")
    r.add_argument("run_id", nargs="?", help="the cloud run's id; with --state, the local run's id when the file "
                   "holds several")
    r.add_argument("--state", type=Path, help="read a local run from the SQLite file `supposing rank --state` wrote")
    r.add_argument("--item", dest="item_id", help="only calls involving this item")
    r.add_argument("--status", choices=["pending", "claimed", "done", "failed"])
    r.add_argument("--limit", type=int, default=50)

    r = add("telemetry", _telemetry, "anonymous usage data: turn it off or on, or see its state and the last "
            "event sent")
    r.add_argument("action", nargs="?", choices=["status", "off", "on"], default="status")
    r = add("mcp", _mcp, "serve the MCP tools over stdio for a local coding agent (needs supposing[mcp])")
    r.add_argument("--local", action="store_true", help="rank with the engine on this machine even if logged in")
    r.add_argument("mcp_args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    sim.add_commands(add)  # the simulation platform's commands (cli/sim.py)
    parser.description = command_list({a.dest: a.help or "" for a in sub._choices_actions})
    return parser


INTRO = ("Two tools in one command: rank documents with LLM judges and confidence intervals (open source, on this "
         "machine or in the cloud), and simulate how people respond (on the hosted simulation API).")
# The top-level help lists the commands by what they are for (`supposing --help`).
COMMAND_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("rank documents (here with your own model, or in the cloud with an API key)",
     ("rank", "run", "datasets", "runs", "results", "comparisons", "samples", "models", "pricing")),
    ("simulate people (on the hosted API, with an API key: supposing login)",
     ("ask", "survey", "variants", "react", "experiment", "market", "populations", "sim", "chats")),
    ("account and tools", ("login", "logout", "whoami", "billing", "usage", "mcp", "telemetry")),
)


def command_list(helps: dict[str, str]) -> str:
    """The commands in their groups, each with its help, wrapped to the terminal as argparse wraps the rest."""
    width = max(60, min(shutil.get_terminal_size().columns - 2, 118))
    pad = max(len(n) for n in helps) + 4
    left = dict(helps)
    out = [*textwrap.wrap(INTRO, width=width), ""]
    for title, names in COMMAND_GROUPS:
        out.append(title + ":")
        for name in [n for n in names if n in left] + ([n for n in left if not any(n in g for _, g in COMMAND_GROUPS)]
                                                        if title == COMMAND_GROUPS[-1][0] else []):
            out += textwrap.wrap(left.pop(name), width=width, initial_indent=("  %-*s" % (pad - 2, name)),
                                 subsequent_indent=" " * pad) or ["  " + name]
        out.append("")
    return "\n".join(out).rstrip()


def _telemetry(args: argparse.Namespace) -> int:
    s = telemetry.set_enabled(args.action == "on") if args.action in ("on", "off") else telemetry.status()
    if args.json:
        emit_json(s)
        return OK
    print("Telemetry: %s" % ("on" if s["enabled"] else "off (%s)" % s["off_because"]))
    print("Install id: %s" % (s["install_id"] or "none yet"))
    print("Last event: %s" % (json.dumps(s["last_event"], indent=2) if s["last_event"] else "none sent"))
    print("What is sent and why: %s" % s["docs"])
    return OK


MCP_MIN_PYTHON = (3, 10)  # the mcp SDK's floor; the rest of the package runs on 3.9


def _mcp(args: argparse.Namespace) -> int:
    """Start the stdio MCP server: cloud tools when an API key resolves, the local engine otherwise."""
    if sys.version_info < MCP_MIN_PYTHON:
        raise CliError("The MCP server needs Python %d.%d or later (this is %d.%d); run: uvx --python 3.12 'supposing[mcp]' mcp"
                       % (*MCP_MIN_PYTHON, *sys.version_info[:2]), code="python_too_old", exit_code=USAGE)
    try:
        from ..mcp_server import main as mcp_main  # type: ignore[import-not-found]
    except ImportError as exc:
        raise CliError("The MCP server needs the mcp package (%s)." % exc, code="mcp_not_installed",
                       exit_code=USAGE, hint="Run it with uvx --python 3.12 'supposing[mcp]' mcp, or keep it: uv tool install --python 3.12 "
                       "'supposing[mcp]'") from exc
    rest = list(args.mcp_args)
    if args.local:
        rest.insert(0, "--local")
    return int(mcp_main(rest) or 0)


_CLOUD_EXIT = {"insufficient_credit": NEEDS_CREDIT, "no_api_key": AUTH, "unauthorized": AUTH, "invalid_api_key": AUTH, "invalid_session": AUTH,
               "connection_error": UNAVAILABLE, "server_error": UNAVAILABLE, "internal_error": UNAVAILABLE,
               "bad_response": UNAVAILABLE, "no_items": USAGE}


def _from_cloud(exc: CloudError) -> CliError:
    code = _CLOUD_EXIT.get(exc.code)
    if code is None:
        code = (NOT_FOUND if exc.status == 404 or exc.code.endswith("_not_found")
                else UNAVAILABLE if (exc.status or 0) >= 500 or exc.status == 429 else REFUSED)
    return CliError(exc.message, code=exc.code, exit_code=code, hint=exc.hint,
                    extra={"request_id": exc.request_id} if exc.request_id else None)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    Parser.json_errors = "--json" in argv
    try:
        args = build_parser().parse_args(argv)
    except CliError as exc:
        return error(exc, True)
    started, code = time.monotonic(), None
    try:
        code = _dispatch(args)
        return code
    finally:  # one anonymous event per command, unless telemetry is off (see telemetry.py)
        telemetry.finish(telemetry.command_name(args), code, time.monotonic() - started)


def _dispatch(args: argparse.Namespace) -> int:
    try:
        return args.handler(args)
    except CliError as exc:
        return error(exc, args.json)
    except CloudError as exc:
        err = _from_cloud(exc)
        if exc.code == "insufficient_credit":  # say where to top up, in words and in --json
            from ..cloud import Client

            with Client(api_url=getattr(args, "api_url", None), source="cli") as sp:
                err.extra = billing.topup_hint(sp)
        return error(err, args.json)
    except KeyboardInterrupt:
        hint = getattr(args, "interrupt_hint", None)
        return error(CliError("Interrupted.", code="interrupted", exit_code=INTERRUPTED, hint=hint), args.json)
    except Exception as exc:  # a bug or an odd environment: one line (JSON under --json), never a bare traceback
        if os.environ.get("SUPPOSING_DEBUG"):
            raise
        return error(CliError("unexpected error: %s: %s" % (type(exc).__name__, str(exc)[:500]), code="internal_error",
                              exit_code=RUN_FAILED, hint="Rerun with SUPPOSING_DEBUG=1 for the traceback, and report "
                              "it: https://github.com/simulplatform-ai/supposing/issues"), args.json)


if __name__ == "__main__":
    sys.exit(main())
