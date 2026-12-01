# ELLIPSE essays: pairs against scoring each essay alone

100 learner essays from the [ELLIPSE corpus](https://github.com/scrosseye/ELLIPSE-Corpus) (CC BY 4.0), ranked by Claude Haiku two ways with the same rubric: in pairs (the engine) and by scoring each essay alone. The measure is the share of the 3,758 essay pairs the two raters' average separates that a ranking puts in the same order (a tie counts as half; a random order scores 50%).

```sh
uv run python examples/backtest_ellipse/backtest.py
```

This replays the recorded verdicts in `verdicts-haiku-2026-11-21.json` and makes no judge calls. It downloads the corpus's test split and rater scores (checked by SHA-256) and takes two to four minutes, most of it the equal-budget refits. The output is `results-haiku-2026-11-21.json`. `--fresh` judges again with Claude Haiku through a Claude Code login.

## What it prints

- `results`: each ranking's same-order share and Spearman correlation with the raters' average, with 90% bootstrap intervals over essays. Pairwise used 800 calls (8 rounds, every pair judged in both orders, twice the engine's default); scoring alone used 100.
- `pairwise_at_fewer_calls`: what pairwise gets with fewer calls (below).
- `judge_checks`: the engine's own grade of the judge on the 800 verdicts (`supposing.report.judge_checks`), with its summary line.

## Equal budget: how it is computed

The run judged every pair in both orders, so every pair has two recorded verdicts, one for each essay shown first. A run that judged each pair once would have one of them, with the essay shown first chosen by a coin flip (that is what the engine does). So, with no new calls:

1. Keep the pairs of the first rounds: rounds 1 and 2 (100 pairs) for 100 calls, the same budget as scoring alone; all 8 rounds (400 pairs) for 400 calls, the engine's default.
2. For each pair, keep one of its two verdicts at random, with equal chance.
3. Fit the engine's ratings to the kept verdicts and measure the same-order share.
4. Repeat 200 times (seed 1). Report the mean and the 5th and 95th percentiles.

`same_order_mean` is the figure to quote: the expected result of a one-order run at that budget on these pairs. `runs_own_order` is one particular draw: the first verdict of each pair, the order the engine itself drew for that pair. It is reported because it is the obvious single number to compute, and it differs: 70.7% at 100 calls against a mean of 73.6% (5th to 95th percentile 70.6% to 76.2%). The judge picked the essay shown first 64% of the time and gave the same verdict in both orders only 61% of the time, so which essay happens to be shown first moves the result by several points; the run's own order is one draw from that spread, near its low end. At 400 calls the two agree (82.7% and 82.9%).

Limit: after round 1, the engine chose each round's pairs from the verdicts so far, and those included both orders. A run judging one order would have paired rounds 2 to 8 slightly differently, so these figures approximate such a run rather than replay it.

## Results (supposing on platform main, 2026-11-29)

| Ranking | Calls | Same order as the raters' average |
|---|---|---|
| Pairs, as run (both orders) | 800 | 85.6% |
| Pairs, one order, all 8 rounds | 400 | 82.9% (80.7 to 85.1) |
| Pairs, one order, rounds 1 and 2 | 100 | 73.6% (70.6 to 76.2) |
| Same model scoring each essay alone, 1 to 5 | 100 | 67.1% (62.6 to 72.0) |
| Word count (no model) | 0 | 57.0% |

Pairs' rows at 100 and 400 calls give the 5th to 95th percentile over draws of the order shown; scoring's and word count's give 90% bootstrap intervals over essays, so the two kinds of range are not comparable.

Judge checks: same winner in both orders 61% (poor), first-shown text wins 64% (poor), split-half reliability 0.71 (caution), length vs rating +0.29 (good). The engine's summary: "Treat with care: the judge often changed its mind when the two texts swapped places."

One sample, one prompt ("Distance learning"), one run. ELLIPSE was public before the model's training data, so the essays may be in it.
