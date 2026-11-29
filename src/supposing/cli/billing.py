"""Plan, credit and prices: `supposing billing`, `supposing pricing`, `supposing usage`.

Runs on our model key are paid from the workspace's prepaid credit. Runs on your own OpenRouter key (on the
Subscription), the mock judge and claude_cli are never billed. Every amount comes from the API; nothing here knows a price.
"""
from __future__ import annotations

import argparse
from typing import Any

from ..cloud import Billing, Client, CloudError, Estimate
from .output import OK, emit_json, info, table


def _client(args: argparse.Namespace) -> Client:
    return Client(api_url=args.api_url, source="cli")


def _usd(v: float) -> str:
    return "$%.2f" % v if abs(v) >= 0.01 or v == 0 else "$%.4f" % v


def topup_hint(sp: Client) -> dict[str, Any]:
    """Where to add credit, for an insufficient_credit error: the web page and the CLI command. Best effort."""
    out: dict[str, Any] = {}
    try:
        b = sp.billing.get()
    except CloudError:
        return out
    if b.topup_url:
        out["topup_url"] = b.topup_url
    if b.enabled and b.topup_options_usd:
        out["topup_command"] = "supposing billing topup %d" % b.topup_options_usd[0]
    out["balance_usd"] = b.balance_usd
    return out


def balance_after(sp: Client, est: Estimate) -> str | None:
    """For a billed run: 'balance $2.00, $1.74 after at most'. None for runs that are not billed."""
    if not est.billed or est.est_cost_usd is None:
        return None
    try:
        b = sp.billing.get()
    except CloudError:
        return None
    after = b.balance_usd - est.est_cost_usd
    if after < 0:
        return "balance %s, short by %s" % (_usd(b.balance_usd), _usd(-after))
    return "balance %s, %s after at most" % (_usd(b.balance_usd), _usd(after))


def _of(used: int, limit: int | None) -> str:
    return "%s of %s" % (f"{used:,}", f"{limit:,}") if limit is not None else "%s (unlimited)" % f"{used:,}"


def plan_lines(u: dict[str, Any]) -> list[str]:
    """The plan and its usage, as `supposing billing` prints them. Empty for a server without plans."""
    limits = u.get("limits") or {}
    if "plan_name" not in u:
        return []
    out = ["Plan: %s" % u["plan_name"]]
    sub = u.get("subscription") or {}
    if u.get("plan") == "subscription" and sub.get("cancel_at_period_end") and sub.get("current_period_end"):
        out[0] += " (canceled; until %s)" % str(sub["current_period_end"])[:10]
    elif sub.get("grace_until") and u.get("plan") == "subscription":
        out[0] += " (payment failed; update the card by %s: supposing billing portal)" % str(sub["grace_until"])[:10]
    out.append("  datasets            %s" % _of(u.get("datasets", 0), limits.get("datasets")))
    out.append("  largest dataset     %s documents, up to %s" % (f"{u.get('largest_dataset_items', 0):,}",
                                                                f"{limits.get('items_per_dataset', 0):,}"))
    out.append("  rankings this month %s" % _of(u.get("runs", 0), limits.get("runs_per_month")))
    if u.get("plan") == "free" and u.get("upgrade_url"):
        out.append("Unlimited datasets and rankings: supposing billing subscribe, or %s" % u["upgrade_url"])
    return out


def show(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        b = sp.billing.get()
        try:
            u: dict[str, Any] = sp.usage()
        except CloudError:
            u = {}
    if args.json:
        emit_json({**b.to_dict(), "usage": u or None})
        return OK
    for line in plan_lines(u):
        print(line)
    print("Balance %s%s" % (_usd(b.balance_usd), ", %s held by running runs" % _usd(b.held_usd) if b.held_usd else ""))
    if not b.enabled:
        print("Billing is off on this server: runs on your own OpenRouter key and the mock judge still work.")
        return OK
    print("Add credit: supposing billing topup <%s>%s" % (
        "|".join(str(x) for x in b.topup_options_usd), " or %s" % b.topup_url if b.topup_url else ""))
    print("On the Subscription, runs on your own OpenRouter key (Settings) are never billed. Free on this machine: "
          "supposing rank with your key. Prices: supposing pricing")
    return OK


def ledger(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        page = sp.billing.ledger(limit=args.limit)
    if args.json:
        emit_json({"data": [e.to_dict() for e in page.data], "next_cursor": page.next_cursor})
        return OK
    if not page.data:
        print("No credit movements yet.")
        return OK
    print(table([[str(e.created_at or "")[:16], e.kind, ("+" if e.amount_usd > 0 else "") + _usd(e.amount_usd),
                  e.run_id or "", _with_split(e.note or "", e.raw)] for e in page.data],
                ["when", "kind", "amount", "run", "note"], right={2}))
    return OK


def _with_split(note: str, raw: dict[str, Any]) -> str:
    """Token pricing: a run's settlement names its model cost and usage fee."""
    if raw.get("model_cost_usd") is None:
        return note
    return "%s (model %s + fee %s)" % (note, _usd2(raw["model_cost_usd"]), _usd2(raw.get("fee_usd") or 0))


def topup(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        session = sp.billing.checkout(args.amount)
    if args.json:
        emit_json({"amount_usd": args.amount, **session.to_dict()})
        return OK
    info("Open this page to pay %s; it shows the credit that buys. The credit arrives as soon as the payment is "
         "confirmed." % _usd(args.amount))
    print(session.url)
    return OK


def subscribe(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        session = sp.billing.subscribe()
    if args.json:
        emit_json(session.to_dict())
        return OK
    info("Open this page to start the Subscription. The plan changes as soon as the payment is confirmed.")
    print(session.url)
    return OK


def portal(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        session = sp.billing.portal()
    if args.json:
        emit_json(session.to_dict())
    else:
        print(session.url)
    return OK


def pricing(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        p = sp.pricing()
    if args.json:
        emit_json(p.to_dict())
        return OK
    if p.pricing == "tokens":
        return _token_pricing(p)
    if p.pricing == "catalogue":
        return _catalogue_pricing(p)
    print("Price of one judge call on our model key%s:" % (" (provisional)" if p.provisional else ""))
    print()
    print(table([[t.name, "$%.4f" % t.price_per_call_usd if t.price_per_call_usd < 0.01 else "$%.3f" % t.price_per_call_usd,
                  ", ".join(t.examples)] for t in p.tiers], ["tier", "per call", "for example"], right={1}))
    print()
    unit = p.unit_bytes or p.unit_chars
    print("One call covers up to %s bytes of everything the judge reads: both items, the rubric and our instructions "
          "(about %s characters of English; Chinese, Japanese or Korean text uses about 3 bytes a character). A "
          "longer call counts as more than one." % (f"{unit:,}", f"{p.unit_chars:,}"))
    line = "On the Subscription, runs on your own OpenRouter key are never billed."
    if p.min_topup_usd:
        line += " Credit is added in whole dollars, from %s." % _usd(p.min_topup_usd)
    if p.free_grant_usd > 0:
        line += " New workspaces get %s of credit." % _usd(p.free_grant_usd)
    print(line)
    return OK


def _token_pricing(p: Any) -> int:
    """Token pricing: each model's list price, the fees on their own lines, and a worked example."""
    fees = p.fees or {}
    print("Billed runs pay the judge model's list price per token, plus a usage fee.")
    print()
    if p.models:
        print(table([[m.get("level") or "", m["id"], "$%.2f" % m["usd_per_mtok_input"], "$%.2f" % m["usd_per_mtok_output"]]
                     for m in p.models], ["level", "model", "input / 1M tokens", "output / 1M tokens"], right={2, 3}))
    else:
        print("Model list prices are unavailable right now; billed runs wait until they are known.")
    print()
    print("Usage fee:  %g%% on top of the model's list price" % (fees.get("usage_fee_pct", 0) * 100))
    examples = ", ".join("%s buys %s" % (_usd2(e["paid_usd"]), _usd2(e["credit_usd"])) for e in fees.get("examples") or [])
    print("Top-ups:    nothing is added to what you pay; a payment buys (paid - %s) / %g of credit%s"
          % (_usd2(fees.get("processing_usd", 0)), 1 + fees.get("processing_pct", 0), " (%s)" % examples if examples else ""))
    ex = p.example
    if ex:
        print()
        print("Example: %d documents of about %d words, %d rounds = %d judge calls on %s: about %s, at most %s."
              % (ex["items"], ex["words_per_item"], ex["rounds"], ex["calls"], ex["model"], _usd2(ex["expected_usd"]),
                 _usd2(ex["max_usd"])))
    print()
    line = "On the Subscription, runs on your own OpenRouter key are never billed."
    if p.min_topup_usd:
        line += " Payments are whole dollars, from %s." % _usd(p.min_topup_usd)
    print(line)
    return OK


def _catalogue_pricing(p: Any) -> int:
    """Catalogue pricing: our price per model per million tokens read and written, by level, with what the worked
    example costs on each."""
    print("Billed runs pay each model's price for the text its comparisons read and write. Prices are fixed when a run")
    print("starts, and a run never costs more than the amount held for it.")
    print()
    ex = p.example or {}
    if p.models:
        label = "%d docs" % ex["items"] if ex else "example"
        print(table([[m.get("level") or "", m["id"] + (" *" if m.get("default") else ""),
                      "$%s" % _n(m["usd_per_mtok_input"]), "$%s" % _n(m["usd_per_mtok_output"]),
                      _usd2(m["example_usd"]) if m.get("example_usd") is not None else "",
                      "open weights" if m.get("open_weights") else ""] for m in p.models],
                    ["level", "model", "1M read", "1M written", label, ""], right={2, 3, 4}))
        print()
        print("* the level's default (--judge economy, quick, balanced or thorough).")
    else:
        print("Model prices are unavailable right now; billed runs wait until they are known.")
    if ex:
        print("Example: %d documents of about %d words, %d rounds = %d comparisons on %s: about %s, at most %s."
              % (ex["items"], ex["words_per_item"], ex["rounds"], ex["calls"], ex["model"], _usd2(ex["expected_usd"]),
                 _usd2(ex["max_usd"])))
    print()
    line = ("Any other model runs on your own OpenRouter key on the Subscription, with no usage fee from us; on your own "
            "machine, supposing rank with your key is free.")
    if p.min_topup_usd:
        line += " Credit is added in whole dollars, from %s; $1 buys $1 of credit." % _usd(p.min_topup_usd)
    print(line)
    return OK


def _n(x: float) -> str:
    return ("%.4f" % x).rstrip("0").rstrip(".") if x < 1 else "%.2f" % x


def _usd2(x: float) -> str:
    return "$%.2f" % x if x >= 0.01 else "$%.4f" % x


def usage(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        u = sp.usage()
        try:
            b: Billing | None = sp.billing.get()
        except CloudError:
            b = None
    if args.json:
        emit_json({**u, "billing": b.to_dict() if b else None})
        return OK
    print("%s so far: %d runs, %d judge calls, %s of model spend (%s on our key)." % (
        str(u.get("month", ""))[:7], u.get("runs", 0), u.get("judge_calls", 0), _usd(u.get("cost_usd") or 0),
        _usd(u.get("platform_cost_usd") or 0)))
    if b:
        print("Credit balance %s." % _usd(b.balance_usd))
    return OK


def check_amount(value: str) -> int:
    try:
        amount = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("the amount is whole US dollars, e.g. 10") from exc
    if amount <= 0:
        raise argparse.ArgumentTypeError("the amount must be positive")
    return amount

