"""Cloud commands: login, datasets, run, runs, results, comparisons. They talk to the API over HTTPS only."""
from __future__ import annotations

import argparse
import getpass
import math
import re
import sys
from pathlib import Path
from typing import Any

from ..cloud import Client, CloudError, Run, api_judge, config_path, remove_config, resolve, write_config
from ..cloud.config import key_problem
from ..cloud.records import is_table
from ..ranking import RankConfig
from . import billing, telemetry
from .local import local_comparisons
from .output import (
    AUTH,
    NEEDS_CREDIT,
    OK,
    REFUSED,
    RUN_FAILED,
    USAGE,
    CliError,
    ProgressLine,
    emit_json,
    info,
    plural,
    print_results,
    table,
)
from .shared import (
    COMPARISON_FIELDS,
    cli_judge,
    cloud_judge_inputs,
    confirm,
    judge_label,
    print_comparisons,
    ranking_options,
    result_document,
    rubric_text,
)

UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)


def _client(args: argparse.Namespace) -> Client:
    return Client(api_url=args.api_url, source="cli")


def _short_time(v: Any) -> str:
    return str(v or "")[:16].replace("T", " ")


# --- account --------------------------------------------------------------------------------------------------

def login(args: argparse.Namespace) -> int:
    key = args.api_key
    if not key and not sys.stdin.isatty():
        key = sys.stdin.readline().strip()
        if not key:  # piped or scripted, with nothing on stdin: there is no one to ask
            raise CliError("No API key on stdin.", code="no_api_key", exit_code=AUTH,
                           hint="Pipe the key in (supposing login < key.txt) or pass --api-key.")
    if not key:
        info("Create an API key in the web app under Developers, then paste it here.")
        key = getpass.getpass("API key: ").strip()
    problem = key_problem(key)
    if problem:
        raise CliError("That isn't a whole API key: it %s." % problem, code="invalid_api_key", exit_code=AUTH,
                       hint="Paste the whole key; it was shown once when you created it. Lost it? Create a new one "
                            "in the web app under Developers.")
    url = resolve(api_url=args.api_url).api_url
    with Client(api_key=key, api_url=url, source="cli") as sp:
        me = sp.me()  # check the key works before saving it
    path = write_config(key, url)
    if args.json:
        emit_json({"org_id": me.org_id, "org_name": me.org_name, "api_url": url, "config": str(path),
                   "key_prefix": key[:10]})
    else:
        print("Logged in to %s at %s. Key saved to %s (readable only by you)." % (me.org_name, url, path))
    return OK


def logout(args: argparse.Namespace) -> int:
    removed = remove_config()
    if args.json:
        emit_json({"removed": removed, "config": str(config_path())})
    else:
        print("Removed %s." % config_path() if removed else "Not logged in on this machine.")
    return OK


def whoami(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        me = sp.me()
        source = {"env": "SUPPOSING_API_KEY", "file": str(config_path()), "argument": "--api-key"}.get(
            sp.key_source, sp.key_source)
        try:
            bill = sp.billing.get()
        except CloudError:  # an older server, or billing not reachable: whoami still answers
            bill = None
        if args.json:
            emit_json({**me.to_dict(), "api_url": sp.api_url, "key_from": source,
                       "balance_usd": bill.balance_usd if bill else None})
        else:
            access = " (%s key)" % me.scope if me.scope else ""
            print("%s (%s), key from %s%s, API %s" % (me.org_name, me.org_id, source, access, sp.api_url))
            if bill:
                print("Credit balance $%.2f. Details: supposing billing" % bill.balance_usd)
    return OK


# --- datasets -------------------------------------------------------------------------------------------------

def _push(sp: Client, folder: Path, name: str | None, quiet: bool, reuse: bool = False,
          args: argparse.Namespace | None = None) -> Any:
    def flag(key: str) -> Any:
        return getattr(args, key, None)

    try:
        ds = sp.datasets.push(folder, name, reuse=reuse, text_fields=flag("text_fields"), id_field=flag("id_field"),
                              title_field=flag("title_field"), metadata_fields=flag("metadata_fields"),
                              sheet=flag("sheet"), redact=bool(flag("redact")))
    except FileNotFoundError as exc:
        raise CliError(str(exc), code="not_a_folder", exit_code=USAGE,
                       hint="Pass a folder of .md, .txt or .html files.") from exc
    if not quiet:
        if ds.reused:
            info("Using dataset \"%s\" (%s): the same %s were uploaded before." % (
                ds.name, ds.id, plural(ds.n_items, "file")))
        else:
            info("Uploaded %s from %s as dataset \"%s\" (%s)." % (plural(ds.n_items, "item"), folder, ds.name, ds.id))
        for group in ds.duplicates[:5]:
            names = ", ".join(i.get("source_id") or i.get("title") or "" for i in group.get("items") or [])
            info("Likely duplicates (%s, %.0f%% alike): %s" % (group.get("kind"), 100 * (group.get("similarity") or 0),
                                                               names))
        if ds.skipped:
            info("Skipped %d: %s" % (len(ds.skipped), ", ".join(s["path"] for s in ds.skipped[:5])
                                            + (" ..." if len(ds.skipped) > 5 else "")))
        for note in (ds.raw.get("warnings") or [])[:5]:  # e.g. "notes.txt: not UTF-8; read as Windows-1252"
            info(note)
    return ds


def datasets_push(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        ds = _push(sp, args.folder, args.name, args.json, args=args)
    if args.json:
        emit_json({**ds.to_dict(), "skipped": ds.skipped, "duplicates": ds.duplicates, "reused": ds.reused})
    else:
        print(ds.id)
    return OK


def datasets_list(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        page = sp.datasets.list(limit=args.limit)
    if args.json:
        emit_json({"data": [d.to_dict() for d in page.data], "next_cursor": page.next_cursor})
    elif not page.data:
        print("No datasets yet. Upload one: supposing datasets push ./folder")
    else:
        print(table([[d.id, str(d.n_items), _short_time(d.raw.get("created_at")), d.name] for d in page.data],
                    ["id", "items", "created", "name"], right={1}))
    return OK


def datasets_get(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        ds = sp.datasets.get(args.dataset_id)
        items = list(sp.datasets.iter_items(ds.id))  # the API pages them (GET /v1/datasets/{id}/items)
    if args.json:
        emit_json({**ds.to_dict(), "items": [i.to_dict() for i in items]})
        return OK
    print("%s  %d items  %s" % (ds.name, ds.n_items, ds.id))
    if items:
        print()
        print(table([[i.id, str(i.n_words), i.title] for i in items], ["item id", "words", "title"], right={1}))
    return OK


def datasets_delete(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        sp.datasets.delete(args.dataset_id)
    if args.json:
        emit_json({"deleted": args.dataset_id})
    else:
        print("Deleted dataset %s." % args.dataset_id)
    return OK


# --- runs -----------------------------------------------------------------------------------------------------

def _progress_text(run: Run, leader: str | None = None) -> str:
    p = run.calls
    total = max(p.total, run.planned_calls)
    text = "%s · round %d · %d/%d calls · $%.4f" % (run.status, run.round, p.done, total, run.cost_usd)
    return text + (" · leading: %s" % leader if leader else "")


def _follow(sp: Client, args: argparse.Namespace, run: Run, estimate: dict[str, Any] | None,
            skipped: list[dict[str, str]] | None = None) -> int:
    """Wait for a run, then print its results. Shared by `run` and `runs watch`."""
    args.interrupt_hint = "The run keeps going on the server. Follow it again: supposing runs watch %s" % run.id
    bar = ProgressLine()
    run = sp.runs.wait(run.id, on_progress=lambda r: bar.update(_progress_text(r)), poll_interval=1.0,
                       on_event=lambda e: bar.update(_progress_text(e.data, e.leaders[0].title if e.leaders else None)))
    bar.end()
    results = sp.runs.results(run.id)
    rows = _all_comparisons(sp, run.id) if getattr(args, "with_comparisons", False) else None
    if args.json:
        emit_json(result_document(run.to_dict(), estimate, results.to_dict(), skipped, rows))
    else:
        if run.status != "done":
            info("Run %s %s%s" % (run.id, run.status, ": %s (%s)" % (run.error.message, run.error.code)
                                  if run.error else "."))
        print_results(results.to_dict(), scores=getattr(args, "scores", False))
        if run.status_message:
            print(run.status_message)
        print("Cost $%.4f. Every verdict: supposing comparisons %s" % (run.cost_usd, run.id))
        if rows is not None:
            print()
            print_comparisons(rows)
    return OK if run.status == "done" else RUN_FAILED


def _all_comparisons(sp: Client, run_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cursor = None
    while True:
        page = sp.runs.comparisons(run_id, limit=500, cursor=cursor)
        rows += [{k: c.raw.get(k) for k in COMPARISON_FIELDS} for c in page.data]
        if not page.next_cursor:
            return rows
        cursor = page.next_cursor


def _unavailable_hint(sp: Client, provider: str, available: list[str]) -> str:
    """What is missing before this judge can run here, and the one thing to do about it."""
    if provider == "claude_cli":
        return ("Your Claude subscription works only on your own machine: supposing rank ... --judge claude_cli "
                "(uvx supposing rank ...).")
    if provider == "openrouter":
        try:
            payments = sp.billing.get().enabled
        except CloudError:
            payments = False
        if payments:
            return ("Add credit (supposing billing topup <dollars>). On the Subscription you can also use your own "
                    "OpenRouter key; on this machine, supposing rank with your key is free.")
        return ("Payments open soon. Until then, add your own OpenRouter key in Settings to run on your own texts; "
                "`--dry-run` shows the estimate meanwhile.")
    return "Available here: %s." % ", ".join(available or ["none"])


def run(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        source = Path(args.source)
        upload = source.is_dir() or is_table(source) or source.suffix.lower() in (".xlsx", ".xls")
        if not upload and not UUID_RE.match(args.source):
            raise CliError("%s is neither a folder, a JSONL/JSON/CSV file, nor a dataset id." % args.source,
                           code="not_a_folder", exit_code=USAGE,
                           hint="Pass a folder of documents, a .jsonl or .csv file, or an id from "
                           "`supposing datasets list`.")
        if getattr(args, "max_calls", None):
            raise CliError("--max-calls works with supposing rank; cloud runs are capped by cost.", code="unsupported",
                           exit_code=USAGE, hint="Use --max-cost USD to cap a cloud run, or run it on this machine: "
                           "supposing rank %s ... --max-calls N." % args.source)
        told = cloud_judge_inputs(args)  # read and checked before uploading anything
        judge = cli_judge(args, local=False)
        provider = judge["provider"]
        available = sp.settings().get("providers") or []  # before uploading: a refused run leaves no dataset
        missing = None if provider in available else CliError(
            "The %s judge is not available in this workspace yet." % (judge["level"] or provider),
            code="provider_unavailable", exit_code=REFUSED, hint=_unavailable_hint(sp, provider, available))
        if missing and not args.dry_run:  # a dry run still prices it: the cost comes first
            raise missing
        # A folder reuses an identical earlier upload, so retrying (e.g. with --yes after exit 7) adds no copy.
        pushed = _push(sp, source, None, args.json, reuse=True, args=args) if upload else None
        dataset_id = pushed.id if pushed else args.source
        skipped = pushed.skipped if pushed else []
        rubric = rubric_text(args.rubric)
        kw: dict[str, Any] = dict(judge=api_judge(args.judge, args.model), max_cost_usd=args.max_cost,
                                  **ranking_options(args), **told)
        if args.max_chars == "none":  # the API reads up to a limit: set it to the longest document (sp-m1d.79)
            kw.pop("max_chars", None)
            full = (sp.runs.estimate(dataset_id, rubric, **kw).raw.get("long_items") or {}).get("full_max_chars")
            if full:
                kw["max_chars"] = full
        est = sp.runs.estimate(dataset_id, rubric, **kw)
        telemetry.note(local=False, provider=provider, model=judge["model"], level=judge["level"],
                       items=est.raw.get("n_items"), rounds=kw.get("rounds") or RankConfig().rounds,
                       both_orders=bool(kw.get("both_orders")))
        line = est.describe()  # says how many items would be cut, and the max_chars that reads them in full
        credit = billing.balance_after(est)  # billed runs: what the credit will be after
        if credit:
            line += "; " + credit
        # What the API would refuse, from the estimate's blockers: estimate and start agree (sp-m1d.41).
        short = _blocker_error(sp, est, credit) if est.blockers else None
        if args.dry_run:
            stop = missing or short  # what the real start would refuse (sp-m1d.75)
            blocked = {"code": stop.code, "message": stop.message, "hint": stop.hint, **(stop.extra or {})} \
                if stop else None
            if args.json:
                emit_json({"estimate": est.to_dict(), "dataset_id": dataset_id, "skipped": skipped,
                           "can_start": blocked is None, "blocked_by": blocked})
            else:
                info("Estimate: %s" % line)
                if stop:
                    top_up = (stop.extra or {}).get("topup_command")
                    info("Can't start yet: %s %s%s" % (stop.message, stop.hint or "",
                                                       " Top up: %s" % top_up if top_up else ""))
                else:
                    info("Start it: supposing run %s --rubric ... (same flags)" % dataset_id)
            return OK
        if short:
            raise short
        confirm(args, line, est.cost_usd.max == 0, "Add --max-cost to cap the spend.")
        created = sp.runs.create(dataset_id, rubric, name=args.name, **kw)
        if not args.json:
            info("Started run %s." % created.id)
        if args.detach:
            if args.json:
                emit_json(result_document(created.to_dict(), est.to_dict(), None, skipped))
            else:
                print(created.id)
                info("Follow it: supposing runs watch %s" % created.id)
            return OK
        return _follow(sp, args, created, est.to_dict(), skipped)


def _blocker_error(sp: Client, est: Any, credit: str | None) -> CliError:
    """An estimate's first blocker as the error the start would raise, with the top-up link for credit."""
    b = est.blockers[0]
    if b.code == "insufficient_credit":
        message = ("This run holds at most %s of credit while it runs; %s." % (billing.usd(est.held_usd or 0), credit)
                   if credit else b.message)
        return CliError(message, code=b.code, exit_code=NEEDS_CREDIT,
                        hint="Add credit, lower the cost (fewer rounds, fewer items, or a cheaper judge model), or, on "
                        "the Subscription, your own OpenRouter key (never billed). Free on this machine: supposing "
                        "rank.", extra=billing.topup_hint(sp))
    from . import _from_cloud  # the API's code to the CLI's exit code, as for any refusal
    return _from_cloud(CloudError(b.message, code=b.code, hint=b.hint))


REASONS = {"needs_credit": "needs credit", "not_in_catalogue": "not on credit: use your own key",
           "payments_off": "payments open soon", "not_zero_retention": "keeps data", "no_key": "needs a key",
           "price_unknown": "price unknown right now"}


def _mtok(o: dict[str, Any]) -> str:
    p = o.get("prices") or {}
    i, out = p.get("usd_per_mtok_input"), p.get("usd_per_mtok_output")
    return "" if i is None or out is None else "$%s / $%s" % (_num(i), _num(out))


def _small(x: float) -> str:
    """$1.44, $0.03, $0.0044, $0.00005: two decimals from a cent up, else two significant figures."""
    if x >= 0.01 or x <= 0:
        return "$%.2f" % x
    return "$%.*f" % (1 - math.floor(math.log10(x)), x)


def _num(x: float) -> str:
    return ("%.4f" % x).rstrip("0").rstrip(".") if x < 1 else "%.2f" % x


def _catalogue_models(body: dict[str, Any], args: argparse.Namespace, paid_by: str | None) -> int:
    """Four levels, each model at our price per million tokens read / written, open-weight models
    marked; any other model only on your own key. GET /v1/models is one list: catalogue, other, local."""
    rows = list(body.get("data") or [])
    default = next((o.get("level") for o in rows if o.get("default")), None) or "quick"

    def judge(o: dict[str, Any]) -> str:
        return o["level"] if o.get("recommended") and o.get("level") else o["id"]

    def notes(o: dict[str, Any]) -> str:
        out = ["open weights"] if o.get("open_weights") else []
        if not o.get("available", True):
            out.append(REASONS.get(o.get("unavailable_reason") or "", "unavailable"))
        return ", ".join(out)

    def about(o: dict[str, Any]) -> str:
        x = (o.get("cost_usd") or {}).get("expected")
        return "" if x is None else "about " + _small(x)

    def per_call(o: dict[str, Any]) -> str:
        usd = (o.get("cost_usd") or {}).get("per_call")
        return "" if usd is None else _small(usd)

    print(table([[o.get("level") or "", judge(o), o.get("name") or "", _mtok(o), per_call(o),
                  *([about(o), "" if (o.get("cost_usd") or {}).get("max") is None else _small(o["cost_usd"]["max"])]
                              if args.dataset_id else []), notes(o)] for o in rows],
                ["level", "judge", "model", "per 1M read / written", "a comparison",
                 *(["this run", "at most"] if args.dataset_id else []), "notes"],
                right={4, 5, 6} if args.dataset_id else {4}))
    print()
    own = paid_by == "own_key"
    print("Pass the judge column as --judge (default %s). " % default
          + ("On your own key any OpenRouter model works too, at its list price." if own else
             "Any other model runs on your own OpenRouter key on the Subscription (no usage fee from us), or free "
             "on this machine with supposing rank.")
          + ("" if args.dataset_id else " Add --dataset ID to price each for a run."))
    if body.get("next_cursor"):
        info("More models: narrow with --search, or use --json.")
    return OK


def models(args: argparse.Namespace) -> int:
    """The judges to pick from: the levels first, then any OpenRouter model, priced for a dataset."""
    run: dict[str, Any] = {"rounds": args.rounds, "both_orders": args.both_orders or None}
    if args.top_n:
        run.update(top_n=args.top_n)
    flt = "zdr" if args.zdr else "cheapest" if args.cheapest else None
    with _client(args) as sp:
        body = sp.models(args.dataset_id, filter=flt, q=args.search, limit=args.limit, **run)
        paid_by = None if args.json else sp.settings().get("paid_by")
    if args.json:
        emit_json(body)
        return OK
    return _catalogue_models(body, args, paid_by)


def runs_list(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        page = sp.runs.list(dataset_id=args.dataset_id, limit=args.limit)
    if args.json:
        emit_json({"data": [r.to_dict() for r in page.data], "next_cursor": page.next_cursor})
    elif not page.data:
        print("No runs yet. Start one: supposing run ./folder --rubric \"...\"")
    else:
        print(table([[r.id, r.status, "%d/%d" % (r.calls.done, max(r.calls.total, r.planned_calls)),
                      "$%.4f" % r.cost_usd, _short_time(r.raw.get("created_at")), r.name] for r in page.data],
                    ["id", "status", "calls", "cost", "created", "name"], right={2, 3}))
    return OK


def runs_get(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        r = sp.runs.get(args.run_id)
    if args.json:
        emit_json(r.to_dict())
        return OK
    print("%s  %s" % (r.name, r.id))
    print(_progress_text(r))
    print("dataset %s (%s) · judge %s" % (r.dataset_name, r.dataset_id, judge_label(r.judge)))
    print("rubric: %s" % r.config.get("rubric"))
    if r.error:
        print("error: %s (code %s)" % (r.error.message, r.error.code))
    if r.status_message:
        print(r.status_message)
    return OK


def runs_watch(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        return _follow(sp, args, sp.runs.get(args.run_id), None)


def runs_cancel(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        r = sp.runs.cancel(args.run_id)
    if args.json:
        emit_json(r.to_dict())
    else:
        print("Run %s is %s; %d calls were made." % (r.id, r.status, r.calls.done))
    return OK


def results(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        res = sp.runs.results(args.run_id)
    if args.json:
        emit_json(res.to_dict())
    else:
        print_results(res.to_dict(), scores=getattr(args, "scores", False))
    return OK


def comparisons(args: argparse.Namespace) -> int:
    if args.state:
        return local_comparisons(args)
    if not args.run_id:
        raise CliError("Which run? Pass a run id, or --state for a local run.", code="usage", exit_code=USAGE,
                       hint="supposing runs list shows cloud runs; a local run reads from its file: "
                       "supposing comparisons --state run.db")
    with _client(args) as sp:
        page = sp.runs.comparisons(args.run_id, item_id=args.item_id, status=args.status, limit=args.limit)
    if args.json:
        emit_json({"data": [c.to_dict() for c in page.data], "next_cursor": page.next_cursor})
        return OK
    print_comparisons([{k: c.raw.get(k) for k in COMPARISON_FIELDS} for c in page.data])
    if page.next_cursor:
        print("More: --json shows next_cursor.")
    return OK


