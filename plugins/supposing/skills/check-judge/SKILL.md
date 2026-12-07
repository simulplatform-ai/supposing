---
name: check-judge
description: Write a ranking rubric and check the LLM judge against decisions already made (back-test, with a simple baseline) before trusting it.
---

# Write a rubric and check the judge against past decisions

The judge checks on a result say whether the judge agreed with itself, not whether it agrees with the user. Past decisions are how you find out. Do this before a ranking is used for real decisions.

## What you need

Documents whose outcome is known (funded or not, a panel's score, past winners), one file each in a folder, and a CSV of outcomes: a header, then the file name and a number, higher is better. Thirty or more help. With fewer, still run it, but say the interval will be wide; with fewer than 8 on the less common side (say, 8 funded), the back-test gives no interval at all. If the user has no such decisions, say so and stop: there is nothing to check against.

Take out of the documents anything that gives the outcome away (scores, "funded", reviewer notes).

## 1. Write the rubric

One short paragraph from what decided those outcomes: what mattered most, what less, what to ignore. Ask the user rather than inferring it from the outcomes. Keep it in `rubric.md`.

## 2. Estimate, then rank with the judge you will really use

```sh
uvx supposing==0.8.0 rank <folder> --rubric rubric.md --judge <judge> --dry-run
```

Show the user the calls and cost and wait for their agreement. Then:

```sh
uvx supposing==0.8.0 rank <folder> --rubric rubric.md --judge <judge> --with-comparisons --json > ranking.json
```

`--judge mock` makes up its verdicts: use it only to try the steps, never to judge a judge. `claude_cli` uses the user's Claude subscription; `quick` (the default) and the other levels need an OpenRouter key.

## 3. Back-test it, against chance and a simple rule

```sh
uv run --no-project --with "supposing==0.8.0" python ${CLAUDE_SKILL_DIR}/backtest.py ranking.json outcomes.csv
```

AUC is the chance that a document with the better outcome is ranked above one with the worse. 0.5 is a coin toss.

- **The judge's interval is above 0.5 and above the longest-first rule's AUC:** the judge adds something the rule doesn't.
- **The interval reaches the rule's AUC:** not shown to beat "longest first". A sharper rubric, a stronger judge or more documents may change that, or the decisions turned on things the documents don't show.
- **Near 0.5:** the ranking does not predict these decisions. Don't use it for them as it is.

Report both lines and the interval, not the AUC alone.

## 4. Read some verdicts

Look at a few comparisons where the judge disagreed with the outcome (`comparisons` in `ranking.json`, each with the judge's reasoning) and tell the user what it got wrong.

## Don't

- Don't try rubric after rubric on the same decisions and keep the best: it overfits, and the winner looks good only on the decisions it was chosen on. To choose between rubrics, use the library's `tune`, which keeps decisions back and measures the choice on those.
- Don't call a judge good because its checks are good: consistent is not the same as right.
- Don't present a mock judge's back-test as a result.

Docs: https://rank.supposing.app/docs/guides/check-against-past-decisions.md
