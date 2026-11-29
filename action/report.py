"""Write a `supposing rank --json` result to the job summary and the step's outputs."""
from __future__ import annotations

import json
import os
import sys

with open(sys.argv[1]) as f:
    data = json.load(f)
results = data["results"]
board = results["ranking"]["leaderboard"]
summary = results["summary"]
reliability = results["ranking"]["diagnostics"].get("reliability", {}).get("line", "")
progress = data["run"]["progress"]

lines = ["### Supposing ranking", "", summary, "",
         "| Rank | Item | Could be | Wins-losses |", "|---|---|---|---|"]
for row in board:
    title = str(row["title"]).replace("|", "\\|")
    lines.append("| %d | %s | %d-%d | %d-%d |" % (row["rank"], title, row["rank_lo"], row["rank_hi"], row["wins"],
                                                 row["losses"]))
lines += ["", "%d judge calls, $%.2f. Judge checks: %s" % (progress["done"], progress["cost_usd"], reliability),
          "", "\"Could be 2-4\" is the range of places at 90% confidence."]
with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
    f.write("\n".join(lines) + "\n")
with open(os.environ["GITHUB_OUTPUT"], "a") as f:
    f.write("top=%s\nsummary=%s\n" % (board[0]["item_id"], summary.replace("\n", " ")))
print("\n".join(lines))
