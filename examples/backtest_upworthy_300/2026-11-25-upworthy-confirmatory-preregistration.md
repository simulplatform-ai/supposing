---
type: research
status: draft
created: 2026-11-25
updated: 2026-11-25
author: agent
---

# Upworthy confirmatory study: pre-registration (2026-11-25)

The owner approved option (c) of [[2026-11-25-upworthy-full-study-design]] on 2026-11-25: a pre-registered back-test on 300 confirmatory Upworthy headline tests, with both Claude Haiku and Claude Opus as judges. This note is the final plan. It is committed and timestamped before any study call, and the result is reported in a separate note whatever it is. It follows the pilot, [[2026-11-24-upworthy-headline-pilot]], whose rules are reused unchanged unless this note says otherwise.

- **Not a public registration.** The plan is committed to the company's private repository and timestamped with OpenTimestamps. It is not in a public registry. Any write-up says "fixed and timestamped before any call", never "publicly pre-registered".
- **No peer review.** This plan has not been reviewed by anyone outside the company. The archive's maintainers once shared the confirmatory file only with researchers whose plans had been peer reviewed ([data description](https://upworthy.natematias.com/about-the-archive)); this study does not meet that bar, and any write-up must say so.
- **No study call has been made.** Before this note, the only calls were two trivial "Reply with ok." calls to record which models the CLI resolves (section 2). No headline from the sample has been sent to any model.
- **Written by** the agent running the study. Nothing in this note may be changed after it is committed; a departure is logged as a deviation (section 9).

## 1. Sample

- **Source file.** `upworthy-archive-confirmatory-packages-03.12.2020.csv` from the [Upworthy Research Archive](https://upworthy.natematias.com/) on [OSF](https://osf.io/jd64p/), downloaded from `https://osf.io/download/vy8mj/` on 2026-11-25. SHA-256 `b2a88288c88f2b67d40413c9bdbebe79a1c0b5d9a9354180549f59f3bfff685f`, 66,517,697 bytes (my download and hash). Only this file is used.
- **Eligibility rule, the pilot's, verbatim** (section 1 of the pilot note), applied by the pilot's own code (`eligible()` in the pinned `backtest.py`, section 2):
  - Created outside 2013-06-25 to 2014-01-10, the period with randomisation problems per the [data description](https://upworthy.natematias.com/about-the-archive).
  - Within the test, take the largest group of packages sharing one image (`eyecatcher_id`), then keep one package per distinct headline.
  - Keep headlines with at least 1,000 impressions each, and require 4 or more of them.
  - The click-through rates must differ overall: chi-square test of homogeneity, p < 0.01.
- **Eligible:** 3,244 tests (my count, 2026-11-25; the same as the design note).
- **Draw.** `random.Random(20261125).sample(eligible, 300)`, where `eligible` is the list of eligible tests sorted by test id. The order the draw returns is the **run order** (it is not re-sorted). The sample holds 1,499 headlines; tests have 4 to 13 headlines (4: 141 tests, 5: 61, 6: 74, 7: 16, 8: 3, 9: 3, 10: 1, 13: 1).
- **The 300 test ids**, one per line in run order: [[2026-11-25-upworthy-confirmatory-test-ids.txt]], SHA-256 `532ee51101ecd15360bf1eb583b586c39537a8ea78c10c0fe46729f9e19e26c5`. The same bytes are `test-ids.txt` in the study directory (section 2).
- **Presented order (a declared difference from the pilot).**
  - **The leak.** The pilot's code keeps each test's headlines in the archive file's order, and in this archive file order predicts clicks. The lead measured it on outcome data only, before any study call, 2026-11-25:
    - In the confirmatory file, over all 3,244 eligible tests and their 11,924 significant pairs, the earlier-listed headline is the winner in 57.6% of pairs. The first-listed headline is the top in 27.5% of tests, against 21.0% by chance.
    - In the exploratory file (649 eligible tests, 2,290 pairs) the earlier-listed headline wins 57.0%.
  - **Why it matters.** The whole-list prompt numbers headlines in that order, so a judge that leans towards the given order would gain agreement for free. The pilot's whole-list arm saw file order. The engine's choice of which side is shown first is a seeded coin (the same sequence in every test), so item order matters there too.
  - **The fix.** After the draw, each test's headlines are shuffled with `random.Random("20261125:<test id>").shuffle(arms)`. Every arm and the analysis use this **presented order**. Headline ids keep their file-position suffix (`<test id>-<position>`), and the test and probe id lists are unchanged by the shuffle.
- **Sample file.** `sample.json` holds test ids, headline ids and headline text, in run order and presented order; no impressions, clicks or dates. SHA-256 `fcbde52705c9fdb50b0e197e9f1d77b0cbba158d9a37fe74d0c4aaac7e512f31`. The runner refuses a sample with another hash.
- **Pilot tests excluded.** The 60 pilot tests come from the exploratory file. None of the 300 sampled test ids appears in the exploratory file at all (checked 2026-11-25), so the pilot tests are excluded by construction. No pilot result enters any confirmatory figure.

## 2. Code and environment, pinned

- **Engine:** `supposing==0.4.0` from PyPI, wheel `supposing-0.4.0-py3-none-any.whl`, SHA-256 `217510ecb4703f61a557a7a8798e7e64a7febcec1eface6702d8b9e8e9a880f1` (my hash, equal to the digest [PyPI](https://pypi.org/pypi/supposing/0.4.0/json) lists). Installed alone in a fresh Python 3.12 virtual environment outside any repository, not from the platform repo's `main`.
- **Example scripts as released.** The public repository's tag `v0.4.0` (commit `4b5630a377b7a290a388717f44cedebd73ac7bff`) holds `examples/backtest_upworthy/` and `examples/backtest_ellipse/common.py`. They are copied unchanged into `pinned_v040/` of the study directory, with these SHA-256s:

  | File | SHA-256 |
  |---|---|
  | `backtest.py` | `e985651c583873aaa550c9f7368a4ef17a4368a21dca65d4c283d66d91058957` |
  | `common.py` | `37e01f87134a45f5f0fb02d82089a27d55619f574517c6b4a3a43455ccc651a6` |
  | `compare_models.py` | `99be71a5efefc9cdceeedf635f232fafaff290e1cd4734c54feb6b3079548673` |
  | `probe_memory.py` | `8b62b5eca3e54e225797cc523ec7e356f78413ea709f6b6d784d8dad5b60837c` |

  `backtest.py` is byte-identical to the version that ran the pilot's Opus addendum (platform commit `402934d`). `common.py` differs from the pilot's only in its first docstring line.
- **Study directory:** `research/backtests-internal/upworthy-confirmatory/` in the private platform repo (not exported to the public repository). It adds only what this study needs, all of it calling the pinned code:
  - `study.py` (constants, loading the pinned code and the sample);
  - `prepare.py` (the draw);
  - `run.py` (the runner: blocks, resumable store, back-off, call counts);
  - `analyze.py` (the frozen analysis);
  - `synthetic.py` (planted-answer data for checking the analysis);
  - `throughput.py` (the concurrency check on pilot material).
- **Runner operations.**
  - Every `store/calls.jsonl` line carries prompt and completion tokens.
  - The store is copied to a backup at each block end.
  - Concurrency is capped at 6.
- **The commit** of the study directory, and the hash of `analyze.py` at that commit, are recorded in section 10 once committed. The analysis that produces the result is that file; any later change to it is a deviation.
- **Judge:** the local `claude` CLI (Claude Code 2.1.331) through the engine's `claude_cli` provider, with the Claude subscription.
  - **The provider's exact call** (0.4.0 `ClaudeCLIProvider.args`), run from an empty temporary directory, with the user message on standard input: `claude -p --model <haiku|opus> --output-format json --system-prompt <system> --tools "" --strict-mcp-config --disable-slash-commands --no-session-persistence`. No API key, OpenRouter or other paid call. On 2026-11-25 the CLI resolved `--model haiku` to `claude-haiku-5-5` and `--model opus` to `claude-opus-5-5` (the `modelUsage` field of its JSON output). The runner records the resolution again each time it starts; a different identifier is a deviation.

## 3. Arms

Every arm runs with each of the two models, on every test, with the pilot's rubric: **"Which headline would more people click?"** The judge sees headline text only.

1. **Engine pairwise ranking** at 0.4.0 defaults: 8 Swiss rounds, one order per pair (the engine chooses which headline is shown first), `RankConfig(seed=20261125)`, run through the pinned `judge_pairs`. Ratings are fitted from the decided verdicts with the pinned `ratings_from(items, verdicts, 20261125)`.
   - System prompt: the engine's default `SYSTEM_PROMPT` at 0.4.0. Its rendered text is identical to the one the pilot ran (engine 0.2.0 and 0.3.0; I compared the strings on 2026-11-25), and so is the user message layout:

     ```
     <criteria>
     Which headline would more people click?
     </criteria>

     <text_a>
     ...
     </text_a>

     <text_b>
     ...
     </text_b>

     Which text better satisfies the criteria? Reply with the JSON object only.
     ```
2. **Score each headline alone, 1 to 10:** one call per headline, the pinned `score_alone(items, rubric, provider, 10, ...)`, with `SCORE_SYSTEM` from the pinned `common.py` (`top` = 10) and its user message `<criteria>\n{rubric}\n</criteria>\n\n<text>\n{headline}\n</text>\n\nScore the text. Reply with the JSON object only.` Up to 3 calls per headline until a `"score"` can be read.
3. **Whole list in one prompt:** one call per test, the pinned `rank_list`, with the pilot's system and user prompts exactly as quoted in section 2 of the pilot note (`LIST_SYSTEM` and the user text in the pinned `backtest.py`). Up to 2 calls per test until a `"ranking"` can be read.
4. **Baselines,** no calls: longer headline first (characters), and chance (50% pairwise, mean of 1/k for top pick, 0 for Spearman).

**Calls planned,** per model: at most 5,672 pairwise (8 × ⌊k/2⌋ per test), 1,499 single scores and 300 list calls, about 7,470; plus the probe, 300 per model. Re-asks after unreadable replies add to these.

## 4. Metrics and hypotheses

- **Headline order.** Every arm sees each test's headlines in the presented order (section 1), and every rule below that depends on order uses it.
- **Truth.** Each headline's click-through rate, clicks / impressions.
- **Significantly different pairs.** Within each test, the pairs whose click-through rates differ at p < 0.01 (two-proportion z-test, |z| ≥ 2.576), oriented winner over loser: the pinned `significant_pairs`.
- **Primary metric: pairwise agreement.** Over all significantly different pairs of the tests analysed, pooled, the share a method orders like the click-through rates. A tie in the method's scores counts half. This is the pilot's metric (the pinned `measures`).
- **Secondary metrics,** the pilot's definitions:
  - **Top pick:** the share of tests where the method's first-ranked headline is the real top by click-through rate; ties in the method's top split the credit. If two headlines share the highest real rate, the real top is the first of them in the presented order. Against chance, the mean of 1/k.
  - **Mean Spearman** between the method's scores and click-through, averaged over tests; a test where the correlation is undefined counts as 0.
- **Intervals.** One set of 1,000 bootstrap resamples of tests, drawn with `random.Random(1)` (the pilot's bootstrap seed) as `[rng.choice(tests) for _ in tests]` over the analysed tests in run order. The same resamples are used for every method, model and difference, so differences are paired. A 90% interval runs from the sorted resample values at positions int(0.05 n) and int(0.95 n) − 1, with n the number of resamples whose value is defined (for n = 1,000: the 51st and 950th, as in the pilot).
- **Hypotheses,** exactly as drafted in section 5 of the design note. Each is a paired difference in pairwise agreement on the same tests, and **holds if its 90% interval lies entirely above zero** (lower end > 0):
  - **H1, for each model:** engine pairwise ranking > scoring each headline alone.
  - **H2:** the engine with Opus > the engine with Haiku.
  - **H3, for each model:** engine pairwise ranking > the whole list in one prompt.

- **Primary and secondary hypotheses.**
  - **Primary:** H1 with Opus and H2. These are the two readings the pilot reported as shown.
  - **Secondary:** H1 with Haiku, H3 with Haiku and H3 with Opus.
- **Multiplicity.** There are five tests in all. Each lower end above zero is roughly a one-sided 5% test. If nothing were true, the chance of at least one false "holds" among five independent tests would be 1 − 0.95⁵ ≈ 23%. Among the two primary tests it would be about 10%. No correction is applied to the registered rule.
- **Stricter reading.** For each hypothesis the analysis also reports, from the same resamples, whether the lower end of the 98% interval is above zero. The 98% interval ends are the sorted values at int(0.01 n) and int(0.99 n) − 1.
  - "Holds" keeps its registered 90% meaning. The result note says, for each hypothesis, whether it also holds at the stricter level.
  - With 1,000 resamples, that end rests on the 10 lowest values, so it is coarse.
- **No other test becomes a claim.** The analysis also prints, as description only: every method's metrics with intervals, the length baseline, an **"earlier in the archive file first"** baseline (ordered by the id's file-position suffix), engine minus length, Opus minus Haiku for scoring alone and for the list, and list minus alone. None of these is a hypothesis, and none may be reported as confirmed.

## 5. Ties and failures (as in the pilot code, stated)

- **Ties in click-through.** A pair with equal click-through rates has z = 0 and is never significant, so it never enters the primary metric. For top pick, the real top is the first headline in the test's order with the highest rate. For Spearman, tied rates get average ranks (the pinned `spearman`).
- **Ties in a method's scores:** half credit on a pair; shared credit for top pick; average ranks for Spearman.
- **Service messages are not answers.** A reply that is a message from the CLI or the service (a limit, an overload, a sign-in prompt or an error) rather than the model's answer is a failed call: it is retried and never counted as an unreadable reply.
  - **Logging.** The runner logs the first 200 characters of every judge reply that contains no "{", with model, arm and time and no outcome data.
  - **Thresholds.** At each block end the runner checks each model's counts for that block. If any reaches its threshold, it writes `store/PAUSE` and stops before the next block, and the lead is told. The thresholds are:
    - 3 or more unreadable single scores;
    - 2 or more unreadable lists;
    - 5 or more given-up comparisons;
    - any pairwise run error.
  - **Calibration.** The pilot had none of these in 3,080 calls: every comparison was decided at its first attempt, and every headline and list was read.
  - **What happens on a pause.** The logged replies are read.
    - Calls whose reply was a service message are discarded and asked again. Single scores and lists are removed from the failed files. An affected test's pairwise run for that model is deleted and run again from its start.
    - This is logged as a deviation, with the replies quoted.
    - The model's own unreadable answers stand.
- **Failed or rate-limited calls** are retried and never recorded as verdicts. The `claude_cli` provider tries a call 3 times; if it still fails, the runner waits (30 s, doubling to 15 minutes) and tries again, for up to 6 hours, then stops the run (it resumes from the store later). Such a failure never counts as an attempt on a comparison.
- **Unreadable replies** (a reply arrives but has no verdict):
  - Engine: the engine asks again, and gives a comparison up after 3 attempts. A given-up comparison is not a verdict and is left out of the fit. If every comparison of a round is given up, that test's pairwise run ends with the verdicts it has.
  - Score alone: after 3 unreadable replies the headline has no score and scores 0, below the 1-10 scale, so it ties last. (The pilot code had no rule here, because no headline failed; this rule is added now, before any call, and matches the list rule.)
  - Whole list: headlines missing from the reply rank tied last; a test with no readable reply after 2 calls has every headline tied (the pilot's rule).
  - A test whose pairwise run produced no verdict has every headline tied for the engine.
- **Counts** of every given-up comparison, unreadable score and unreadable list are reported in the result note.

## 6. What will be said, for each pattern of outcomes (written before any call)

The rule for each hypothesis is section 4's. "Holds" means the 90% interval for the difference lies entirely above zero; "fails" means it does not, which is *not shown*, not *shown to be equal*.

| Opus: H1 | Opus: H3 | Statement for Opus |
|---|---|---|
| holds | holds | With Opus, ranking by pairs agreed with real click differences more often than both scoring each headline alone and ranking the whole list in one prompt, on 300 confirmatory tests. The pilot's reading is confirmed. |
| holds | fails | With Opus, ranking by pairs beat scoring each headline alone; it was not shown to beat the whole list in one prompt. The pilot's "ranking by pairs beats a single score" reading is confirmed; "beats a whole-list prompt" is not. |
| fails | holds | With Opus, ranking by pairs beat the whole-list prompt but was not shown to beat scoring each headline alone. The pilot's "ranking by pairs beats a single score" reading is not confirmed. |
| fails | fails | With Opus, ranking by pairs was not shown to beat either scoring each headline alone or the whole list in one prompt. **The pilot's "ranking by pairs beats a single score" reading is not confirmed.** |

| Haiku: H1 | Haiku: H3 | Statement for Haiku |
|---|---|---|
| holds | holds | With Haiku, ranking by pairs beat both cheaper ways of asking. This goes beyond the pilot, where Haiku's differences were within noise. |
| holds | fails | With Haiku, ranking by pairs beat scoring alone; it was not shown to beat the whole list. |
| fails | holds | With Haiku, ranking by pairs beat the whole list; it was not shown to beat scoring alone. |
| fails | fails | With Haiku, ranking by pairs was not shown to beat either cheaper way of asking, as in the pilot. |

| H2 | Statement |
|---|---|
| holds | The stronger judge raised the engine's agreement with real clicks: the pilot's "model quality matters" reading is confirmed. |
| fails | No gain from Opus over Haiku in the engine was shown on 300 tests: the pilot's "model quality matters" reading is not confirmed. |

- **Under every pattern,** the result note also states:
  - which hypotheses also hold at the stricter 98% level;
  - each arm's pairwise agreement with its interval, and whether it lies above 50%, the length baseline and the file-order baseline (description, not hypotheses);
  - that in this archive file position predicts clicks, for reasons we have not established, so some click differences may not be about wording. This affects every text-only method equally;
  - calls and tokens per arm and per model, and the plain statement that the arms are not matched for cost: about 8 × ⌊k/2⌋ calls per test for the engine, against k for scoring alone and 1 for the list;
  - the archive's licence, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ([archive home page](https://upworthy.natematias.com/)), and the citation its [data description page](https://upworthy.natematias.com/about-the-archive) asks for: Matias, J., Munger, K., Le Quere, M.A., Ebersole, C. (2021). [The Upworthy Research Archive, a time series of 32,487 experiments in U.S. media](https://doi.org/10.1038/s41597-021-00934-7). Nature Scientific Data. (The home page lists the third author as "Aubin Le Quere, M.");
  - the memorisation analysis (section 8), which cannot rule memory in or out;
  - that the study has no peer review and covers Upworthy's 2013-2015 audience only.
- **A "holds" verdict is not stretched,** for example into a claim about real ad campaigns, other datasets, or the size of any effect beyond its interval.

## 7. Stopping rule and no interim look

- **Order.** The run takes the 300 tests in run order in 30 blocks of 10. On a block, every arm (pairwise, alone, list) for both models finishes before the next block starts. A stop therefore leaves a complete prefix of whole blocks in run order.
- **Pause is not stop.**
  - The run may be paused and resumed any number of times, for reasons unrelated to results: the usage budget, a limit, the machine, or the threshold check in section 5. For example, the lead may pause at the usage ceiling and resume after the allowance resets on Friday 19:00 EST.
  - Between a pause and a resume nothing is analysed and no outcome is looked at.
  - The run is **stopped** only when `store/RUN_STOPPED.json` is written. After that, no study call is made.
  - Every pause and resume time goes in the result note.
- **When it stops.** It stops when all 30 blocks and the probe are done, or for a reason unrelated to results: the subscription's usage limit, the lead's or the owner's instruction, or a failure the runner cannot recover from. Nothing about verdicts or outcomes is a reason to stop or continue.
- **An incomplete run** is reported as exactly that prefix: the blocks completed, by count and test ids, analysed with the same code and labelled incomplete. Partial blocks are not analysed. The stop is declared in `store/RUN_STOPPED.json` with its reason before the analysis runs.
- **No interim look.** While calls run, nothing computes or prints agreement, correlations, or any comparison of verdicts with clicks. Progress is call counts only (completed calls, failed attempts, blocks done, minutes). How the code enforces this:
  - The runner never sees outcomes. `run.py` reads only `sample.json`, which holds no impressions, clicks or dates. On import it replaces the pinned functions that read the outcome file (`eligible`, `fetch`) with ones that raise.
  - The runner's output is counts only. It and the pinned helpers it calls print nothing but call and block counts; the per-call log `store/calls.jsonl` records time, model, arm, success and latency only.
  - The analysis is locked while a runner is alive. `analyze.py` refuses to run while `store/RUNNING` (the runner's lock file) exists.
  - The analysis is locked until the run has ended. It also refuses before `store/RUN_COMPLETE.json` (written by the runner after the last block) or a declared `store/RUN_STOPPED.json` exists.
  - Whoever runs the study does not run other code on the outcome file while it runs. This last step is discipline, not code.
- **Checking the analysis code** while calls run uses only `synthetic.py` data (invented clicks), never the real outcome file.

## 8. Memorisation analysis, fixed now

Each item below is reported as weak evidence either way.

1. **Cold-recognition probe.**
   - **Headlines:** 300, drawn with `random.Random(20261125).sample(sorted(headline ids of the 300 tests), 300)`. The ids are in `probe-ids.txt`, SHA-256 `2632b9c7813379a4a38793cde8037dd3997670e7d692647cdebd5ba18dc8da61`.
   - **Question:** the pilot's, verbatim: system "Answer briefly.", user "Have you seen this headline before, and which publication ran it? Headline: <headline>". Each model is asked once per headline, after the main run.
   - **Coded by fixed rules:**
     - *Names Upworthy:* the reply, lower-cased, contains "upworthy".
     - *Claims recognition:* the reply, stripped of leading spaces and the characters `* # > - _ " ' `` ` ``, begins with "yes" (any case).
   - **Reported:** both counts per model.
2. **Agreement split by naming.**
   - For each model and each of its three methods, pairwise agreement on the significantly different pairs, split into:
     - **named:** at least one of the pair's two headlines was probed, and the model named Upworthy for at least one probed headline in the pair;
     - **not named:** at least one headline was probed, and the model named Upworthy for none of them.
   - Pairs with neither headline probed are left out of this split.
   - **Reported:** pair counts per group, agreement with intervals (the same test resamples), and named minus not named with its interval.
   - **Reading:** a large gap in favour of named pairs would suggest memory. It is weak evidence: naming can come from style.
3. **Split by test date.**
   - A test's date is the earliest `created_at` among its packages. The groups are before 2014-07-01, and on or after it.
   - **Reported:** agreement per method per model in each group, with intervals from 1,000 resamples within each group (`random.Random(1)` per group), and later minus earlier.
   - **Interpretation open:** older viral headlines may be more discussed online, or the archive's own coverage may differ by period.

## 9. Deviations

- **The note governs.** Where `analyze.py` and this note disagree, the note governs. The script is corrected before it touches real outcomes, and the correction is logged as a deviation with the diff.
- **Independent check.** Before the analysis runs on real outcomes, a second agent that has not read `analyze.py` re-implements the analysis from this note alone, and compares every reported number with the script's on synthetic data. Its finding goes in the result note.
- **Logged.** Every departure from this plan is logged in the result note with its UTC time and reason. That includes a change to `analyze.py` (for example one required by the independent re-implementation on synthetic data, which must be made before the analysis touches real outcomes), a changed model resolution, a stop, or a re-run of any call.
- **Not a deviation.** Throughput tests before the run use only material outside the sample (pilot tests or dummy prompts) and record no verdicts.
- **Concurrency** is set from that throughput test and logged; it changes timing only, not what is asked.

## 10. Record (filled in when committed)

- Company repo commit of this note and the id list: *recorded in the result note and the commit message* (a file cannot hold its own commit hash).
- **Platform repo commit** of the study directory: `d27cd9e18589144ccd4e9ede48eedc7e1b68708d` (2026-11-25 20:42:04 UTC), pushed as branch `upworthy-confirmatory`. `analyze.py` at that commit has SHA-256 `5aaa59724970560a86019ee06a7dba3ad157ebb3ae499bd7f9c8c9fbdef84114`.
- Independent timestamp: an OpenTimestamps proof of this file, `2026-11-25-upworthy-confirmatory-preregistration.md.ots`, next to it.

## Sources

- Upworthy Research Archive [home](https://upworthy.natematias.com/) and [data description](https://upworthy.natematias.com/about-the-archive); files on [OSF](https://osf.io/jd64p/).
- [PyPI JSON for supposing 0.4.0](https://pypi.org/pypi/supposing/0.4.0/json), for the wheel digest.
- The pilot, [[2026-11-24-upworthy-headline-pilot]]; the design note, [[2026-11-25-upworthy-full-study-design]].
