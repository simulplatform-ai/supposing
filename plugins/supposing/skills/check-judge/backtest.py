"""Compare a ranking with past decisions, and with a longest-first rule on the same documents.

Usage: python backtest.py RANKING_JSON OUTCOMES_CSV

RANKING_JSON is the output of `supposing rank <folder> ... --json`. OUTCOMES_CSV has a header and two columns:
the document's file name (as in the ranking's item_id) and its outcome, a number where higher is better.
"""

import csv
import json
import sys

from supposing import backtest


def interval(r: dict) -> str:
    # From engine 0.6.2 the interval is None when too few decisions differ from the most common outcome.
    if r.get("auc_lo") is None:
        return "no interval: too few decisions"
    return f"90% interval {r['auc_lo']:.2f}-{r['auc_hi']:.2f}"


def main(ranking_path: str, outcomes_path: str) -> None:
    with open(ranking_path, encoding="utf-8") as f:
        leaderboard = json.load(f)["results"]["ranking"]["leaderboard"]
    with open(outcomes_path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))[1:]
    outcomes = {r[0].strip(): float(r[1]) for r in rows if len(r) >= 2 and r[1].strip()}
    missing = [r["item_id"] for r in leaderboard if r["item_id"] not in outcomes]

    judge = backtest(leaderboard, outcomes)
    longest = sorted(leaderboard, key=lambda r: -r["n_words"])
    rule = backtest([{"item_id": r["item_id"], "rank": i + 1} for i, r in enumerate(longest)], outcomes)

    print(f"Judge:         AUC {judge['auc']:.2f} ({interval(judge)}), n={judge['n']}")
    print(f"Longest first: AUC {rule['auc']:.2f} ({interval(rule)})")
    print(judge["line"])
    if judge.get("auc_lo") is None:
        print("Too few decisions for an interval: no conclusion about the judge.")
    elif judge["auc_lo"] <= 0.5:
        print("The judge's interval includes 0.5: not shown to beat chance on these decisions.")
    elif judge["auc_lo"] <= rule["auc"]:
        print("The judge's interval reaches the rule's AUC: not shown to beat longest-first.")
    else:
        print("The judge's interval is above both chance and longest-first.")
    if missing:
        print(f"{len(missing)} ranked documents had no outcome and were left out: {', '.join(missing[:5])}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
