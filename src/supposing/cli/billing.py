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


def usd(v: float) -> str:
    """$1.28, $0.0173: two decimals from a cent up, four below, so a small amount never reads as $0.00."""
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


def balance_after(est: Estimate) -> str | None:
    """For a billed run: 'balance $2.00, $1.74 after at most'. None for runs that are not billed."""
    if not est.billed or est.balance_usd is None or est.balance_after_usd is None:
        return None
    after = est.balance_after_usd
    if after < 0:
        return "balance %s, short by %s" % (usd(est.balance_usd), usd(-after))
    return "balance %s, %s after at most" % (usd(est.balance_usd), usd(after))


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
    print("Balance %s%s" % (usd(b.balance_usd), ", %s held by running runs" % usd(b.held_usd) if b.held_usd else ""))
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
    print(table([[str(e.created_at or "")[:16], e.kind, ("+" if e.amount_usd > 0 else "") + usd(e.amount_usd),
                  e.run_id or "", e.note or ""] for e in page.data],
                ["when", "kind", "amount", "run", "note"], right={2}))
    return OK


def topup(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        session = sp.billing.checkout(args.amount)
    if args.json:
        emit_json({"amount_usd": args.amount, **session.to_dict()})
        return OK
    info("Open this page to pay %s; it shows the credit that buys. The credit arrives as soon as the payment is "
         "confirmed." % usd(args.amount))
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
    """Receipts, payment details and the Subscription are account settings: a signed-in person manages them in the
    web app, never an API key (sp-m1d.12). This prints the link to that page."""
    with _client(args) as sp:
        url = sp.billing.get().topup_url or "https://rank.supposing.app/app/billing"
    if args.json:
        emit_json({"url": url})
    else:
        info("Sign in and choose Manage subscription for receipts, payment details and the Subscription.")
        print(url)
    return OK


def pricing(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        p = sp.pricing()
    if args.json:
        emit_json(p.to_dict())
        return OK
    return _catalogue_pricing(p)


def _catalogue_pricing(p: Any) -> int:
    """Our price per model per million tokens read and written, by level, with what the worked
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
        line += " Credit is added in whole dollars, from %s; $1 buys $1 of credit." % usd(p.min_topup_usd)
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
        str(u.get("month", ""))[:7], u.get("runs", 0), u.get("judge_calls", 0), usd(u.get("cost_usd") or 0),
        usd(u.get("platform_cost_usd") or 0)))
    if b:
        print("Credit balance %s." % usd(b.balance_usd))
    return OK


def check_amount(value: str) -> int:
    try:
        amount = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("the amount is whole US dollars, e.g. 10") from exc
    if amount <= 0:
        raise argparse.ArgumentTypeError("the amount must be positive")
    return amount

