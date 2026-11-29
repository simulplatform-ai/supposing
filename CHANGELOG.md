# Changelog

## 0.6.6 (2026-11-29)

The package itself is unchanged; this release changes the Claude Code plugin.

### Changed

- **The Claude Code plugin launches this exact engine version.** Its MCP server runs `uvx --python 3.12 'supposing[mcp]==0.6.6' mcp`, and its skills run `uvx supposing==0.6.6` (`check-judge`'s back-test uses `--with "supposing==0.6.6"`), instead of `@latest` and `>=0.6.1`. Each plugin update moves to the engine it was released with, so an older engine in uv's cache is never started. A test fails when the plugin's pin differs from the package version. README and docs keep bare `uvx supposing` for people.

### Added

- **The plugin carries its directory listing details.** `plugin.json` has an icon (`.claude-plugin/icon.png`, 512 by 512), documentation, support, privacy policy and terms links, and the plugin README says what it runs, what it sends where, and what it stores.

## 0.6.5 (2026-11-29)

### Added

- **The Inspect scorer is part of the package.** `uv pip install 'supposing[inspect]'` installs Inspect alongside, and `from supposing.inspect import pairwise_rank` replaces copying `examples/inspect/supposing_scorer.py` (removed; `examples/inspect/pairwise_task.py` now imports from the package). The package registers with Inspect's `inspect_ai` entry point, so `inspect score <log> --scorer supposing/pairwise_rank -S rubric=...` works by name. `import supposing` never imports Inspect; the extra needs Python 3.10 and `inspect-ai>=0.3.202`.
- **Cite this repository.** The repository has a `CITATION.cff`, so GitHub shows "Cite this repository" with Supposing as the author.

## 0.6.4 (2026-11-29)

### Added

The package itself is unchanged; these are additions to the repository: two examples, a GitHub Action and a plugin change.

- **Rank from promptfoo.** `examples/promptfoo/` is a grader for promptfoo's `select-best` assertion: it compares the outputs of each test case in pairs and passes the top-ranked one, and prints every output's range of places to promptfoo's log. It runs free and offline with `judge: mock`; guide at https://app.supposing.app/docs/guides/promptfoo/.
- **Rank from Inspect.** `examples/inspect/` is an Inspect scorer, `pairwise_rank`, that ranks each sample's output among its reference answers in pairs and scores the share of references it ranks above, with the ranking and each text's range of places in the explanation. The judge is a Supposing judge or the Inspect model bound to the `grader` role. Guide at https://app.supposing.app/docs/guides/inspect/.
- **Rank in CI with a GitHub Action.** `action/` is a composite action, `uses: simulplatform-ai/supposing/action@v0.6.4`, that runs `supposing rank` on a folder or a file of model outputs and writes the ranking, with each item's range of places, to the job summary; outputs `top`, `summary` and `result`. A version tag installs the engine of the same version. Guide at https://app.supposing.app/docs/guides/github-action/.

### Changed

- **The Claude Code plugin's MCP server runs `supposing[mcp]@latest`** (`uvx --python 3.12 'supposing[mcp]@latest' mcp`), so an old cached engine is never started.

## 0.6.3 (2026-11-29)

### Fixed

- **The Claude Code plugin's `check-judge` skill handles a back-test that gives no interval.** Since 0.6.2, `backtest()` returns no interval when fewer than 8 decisions differ from the most common outcome; the skill's `backtest.py` failed with a `TypeError` on that. It now prints "no interval: too few decisions" and draws no conclusion. The engine library itself is unchanged.

### Added

- **A Claude Code plugin.** `/plugin marketplace add simulplatform-ai/supposing`, then `/plugin install supposing@supposing`, installs the MCP server on your machine and two skills: `rank-documents`, and `check-judge` (back-test a judge and rubric on past decisions against a longest-first rule). The README also has one-click install links for Cursor and VS Code. (The plugin's files first reached the public repository with 0.6.2.)

## 0.6.2 (2026-11-29)

### Changed

- **`backtest()` gives no interval when there are too few decisions.** With fewer than 8 decisions that differ from the most common outcome (for selected and rejected: fewer than 8 in the smaller group), `auc_lo`, `auc_hi`, `top_k_lo` and `top_k_hi` are `None` and `line` says the decisions are too few for a reliable interval, where it printed, for example, "90% interval 100-100%" for 4 decisions. In simulation such intervals contained the true agreement in 35-80% of samples, not 90%; the intervals still given contained it in 84-93% (`pytest -m stats tests/test_backtest.py`). The result has a new key, `minority`, the count that decides it.

## 0.6.1 (2026-11-28)

### Changed

- **The hosted service takes your own OpenRouter key on the Subscription only.** Messages from `supposing run`, `supposing billing`, `supposing pricing` and `supposing models` now say so: on Pay as you go, runs use the listed models paid from credit; your own key, any model and no usage fee are part of the Subscription. `supposing rank` on your own machine, with your own key, is unchanged and free.

## 0.6.0 (2026-11-28)

### Added

- **`economy`, a fourth judge level: Mistral Nemo** (`mistralai/mistral-nemo`), the cheapest. `--judge economy` works with `supposing run` and `supposing rank`, as `judge="economy"` in Python and in the MCP tools. Its quality is not measured: our published accuracy results were measured with Claude Haiku and Claude Opus.
- **`supposing models` and `supposing pricing` show the hosted model catalogue** when the service prices by it: each model's level, its price per million tokens read and written, what a comparison and the run cost, and which models have open weights. Any other model runs on your own OpenRouter key, with no usage fee. Tier and token pricing print as before.
- **OpenRouter routing options** for `make_provider({"provider": "openrouter", ...})` and `providers.openrouter(...)`: `max_price` (OpenRouter's price ceiling per million tokens), `quantizations` (the host quantisations allowed) and `reasoning` (for example `{"effort": "none"}`). Unset, requests are as before.

### Changed

- **`balanced` is now Claude Sonnet 5.5 and `thorough` Claude Opus 5.5** (`anthropic/claude-sonnet-5.5`, `anthropic/claude-opus-5.5`; were Gemini 3.8 Flash and Claude Sonnet 5.5). `quick` stays Claude Haiku 5.5. Local runs (`supposing rank`, `rank(judge=...)`) pick the new models from this release; cloud runs already do, because the service resolves the level.

## 0.5.0 (2026-11-28)

### Breaking

- **Saved runs from 0.4.0 are refused.** The run fingerprint now covers how a judge that names no winner is handled (the forced-choice ask, then a tie), so a state file (`--state`) or store saved by 0.4.0 raises `RunError` with `code="state_mismatch"` and a message naming 0.4.0, before any call. The file is unchanged; start a new state file, or finish the old run with 0.4.0.
- **`results(max_bootstrap=...)` is gone; use `results(quick=True)`.** Ranges no longer come from resampling, so there is no resample count to cap. `quick=True` takes the smaller sample that live views and top-N planning use. `rating.CI` and `rating.n_bootstrap_for` are removed with it.

### Changed

- **Runs on Python 3.9, 3.10 and 3.11 as well as 3.12 to 3.15** (`requires-python >=3.9`, numpy 2.0 or later), so `uvx supposing ...` and `pip install supposing` work with the stock macOS Python (3.9), Ubuntu 22.04 (3.10) and Debian 12 (3.11), where 0.4.0 refused to install.
- `supposing mcp` still needs Python 3.10 or later (the `mcp` SDK's floor); on 3.9 it stops with one line saying what to run instead: `uvx --python 3.12 'supposing[mcp]' mcp`.
- **`supposing pricing` under token pricing shows what a payment buys.** The hosted service no longer adds a card fee on top of a top-up: a payment of P dollars buys (P - $0.30) / 1.03 of credit, to the cent ($3 buys $2.62, $10 buys $9.42). The pricing table prints that rule with examples from the API's `fees.examples`, and `supposing billing topup` says it opens a page to pay the amount. Tier pricing is unchanged.
- **Every range is computed a new way, so every printed range changes. Scores and places are the same.** The 90% ranges (`rating_lo` and `rating_hi`, `rank_lo` and `rank_hi`, "could be" on the command line) came from re-fitting the model on resampled verdicts. In simulated runs with a known truth those ranges were too narrow: a range labelled 90% held the truth about 8 times in 10, and for the best items of a long list about 2 times in 3. Ranges now come from a sample of the rankings that fit the verdicts (2,000 draws from the Bradley-Terry posterior, with the spread of the items learnt from the run), and are wider. `rating` and `rank` come from the same fit as before and do not change. [Reading the result](https://supposing.app/docs/concepts/intervals) has the table of how often the new ranges held the truth in each kind of simulated collection.
- **What a range means.** A range says where this judge would place the item with unlimited calls on these items. It describes the judge's consistency, not whether the judge is right; whether a judge tracks reality is what a back-test measures.
- **Ranges lean outward away from the middle.** The method pulls the best and worst items toward the pack, so when the range of a truly top item misses, the truth is nearly always further out. Away from the middle less of the sample is left beyond the outer end of a range (down to 1%, from 5% in the middle); the inner end moves out by as much only as far as the item has verdicts against it.
- **Unbeaten and winless items are marked.** No verdict limits the outer end of such an item's score range, so that end rests on how the other items spread. Rows carry `open_end` (`"high"` or `"low"`), and the command line prints an asterisk on that end.
- **A repeated question counts for less.** When the same pair is asked again and the judge repeats its earlier answer, the answer may be a copy and not a fresh opinion. How often that happens is learnt from the run, and a copy adds almost nothing to the ranges. Asking the same pairs again and again no longer makes the ranges look narrow.
- **The verdict sentence has new wording, and each claim has a measured error rate.** "X ranks first." is said when X is the best in at least 97.5% of the sampled rankings; otherwise "X ranks first, but the best could be any of the first k." "N groups stand apart." replaces "N clear tiers.", and a line between two groups needs every item above it to outrank every item below it in at least 97.5% of the sampled rankings. The word "clearly" is no longer used. "The judge can't reliably separate most of these items." is said when fewer than 1 pair in 20 is in a sure order. Collections of 100 items or more with fewer than 6 verdicts per item get a caution line: there the ranges of the best and worst items are too narrow.
- **Top-N runs say "likely in the top N", not "settled".** An item is likely in at a chance of at least 95% and out at 5% or less, as before; in simulated runs "likely in" was wrong for 2% to 7% of items, which is too often for the word "settled". The summary reads "2 items are likely in the top 3; 3 items are contesting the last place.", the group label reads "2 likely in the top 3", and the note on a run that stopped early reads "no item is still open for the top N". Top-N runs save calls by leaving alone the items that are out; they rarely stop early (in simulated typical runs they used about half the planned calls).
- **How often every range and sentence holds is measured and published.** `docs/concepts/intervals.md` is generated from 169,400 simulated runs: how often the ranges held the judge's long-run value for all items, for the truly best tenth and for unbeaten items, and how often each sentence was wrong.
- **New result fields.** Leaderboard rows: `p_first` (the chance this item is the best), `p_best_within` (the chance the best is this row or one above it), `p_split_below` (the chance every row down to this one outranks every row below) and `open_end`. Diagnostics: `pairs_ordered`, the share of pairs whose order holds in at least 95% of the sampled rankings. Results: `n_draws`, the size of the sample; `n_bootstrap` stays as a second name for the same number.
- **An item with fewer than three verdicts keeps its sampled range.** 0.4 gave it the whole leaderboard (rank 1 to n). The sampled range is already wide for such an item; `few_verdicts` still flags it, and an item with no verdict at all still gets 1 to n.
- **Results take longer to compute.** About 0.15 seconds for 12 items, 0.3 for 100 and 2 for 1,000 (8 rounds, on a laptop), where resampling took a fraction of that. Live views and top-N planning use a smaller sample (600 draws).
- **Split-half reliability can differ slightly from 0.4 for the same verdicts.** It draws its random halves from a different stream.

### Fixed

- **A judge that names no winner gives a tie, not an unreadable answer.** In a real run, mistral-nemo answered `{"winner": "None", "reasoning": "... neither document satisfies the criteria"}` in 76 of 156 calls on near-identical items. Each was counted as unreadable, retried, and charged on the hosted service. Now a deliberate no-winner in the winner field (`None`, `null`, `neither`, `tie`, `both`, `equal`, `draw` and the like, never guessed from prose) is asked once more with "You must choose A or B, even if they are close." appended (`supposing.NUDGE`). If the judge still declines, the comparison is a tie: `status="done"`, `Comparison.tie`, no `winner_item`, and half a win to each item in the fit. `judge_pair` still makes at most two model calls (`Verdict.winner` may be `"tie"`, and `Verdict.nudged` says the second call was the nudge). Items that tie share their places: rank ranges and `p_top_n` treat equal ratings as tied, so two items that always tie read 1-2, not 1 and 2. Leaderboard rows have `ties`; `wins` and `losses` count decisive verdicts only. `diagnostics` has `ties`, `tie_rate` and `nudged`. A new **Ties** judge check comes first when there are ties (good under 10%, poor from 25%), and warns that the items may be near-identical or the rubric gives the judge nothing to choose on. `supposing comparisons` and `--with-comparisons` show `tie`, back-tests and `tune` count a tie as half right, and judge functions may return `"tie"`.
- **A judge prompt template is never interpreted.** `JudgePrompt` checked only placeholder names, and `render()` used `str.format`, so a 45-character template such as `{rules:>300000000}{output_format:>300000000}` passed and rendering allocated over a gigabyte (in the hosted API, on one estimate call). A placeholder must now be exactly `{rules}` or `{output_format}`: a format spec, conversion (`!r`), attribute, index or nested brace raises `ConfigError` naming it, before any call, and the hosted run and estimate endpoints answer 422. The template is rendered by plain substitution; `{{` and `}}` are still literal braces.
- **`tune()` splits continuous outcomes.** With a score where every value differs, `train_test_split` put every item in train, so `tune` spent its train calls and then said "the test items need at least two different outcomes". Items are now stratified by rank in neighbouring bins (levels are kept whole, so binary and 1-5 outcomes split as before, with the total rounded to `test_share`), and `tune` checks both sides before any call: a side with no pair to judge raises `ValueError` naming the side, how many items it got, and `test_share`. `backtest()` with continuous outcomes counts the best fifth as the best items for `top_k`, where it counted the single highest value.
- **Empty texts are refused in every input shape.** `rank()` given a mapping (`{"a": "", "b": "..."}`) ranked empty and whitespace-only texts; it now raises `RunError` (`invalid_items`) before any call, as list input did. `run_ranking` runs the same checks on its `Item` list, a repeated id has `code="invalid_items"`, and a file path or a number in place of a text says what to pass instead.
- **`compare_options` names a winner for 2 to 4 options.** Each pair is judged 8 times in both orders, and a winner is named only when the judge preferred it in at least 7 of 8 calls against every other option (a judge with no preference does that less than 1 time in 10); otherwise the answer says "No clear winner" with the closest record. The answer and `winner`/`head_to_head` in the result give the counts. 0.4.0 judged each pair once, so 2 or 3 options always came out tied. 2 options now make 8 calls, 3 make 24, 4 make 48; 5 to 8 options make one round in both orders and are answered from the ranking. `estimate_only=true` shows the calls and cost first. Both the local and the hosted tool.
- **The judge line says "consistent" only after a consistency check.** With one round there are no split halves and no second order, yet `supposing rank --rounds 1` printed "The judge was consistent: first-shown text wins 83%". Without split-half reliability or both orders the line now reads "Too few comparisons to check the judge's consistency yet: ...", and a first-shown share more than 5 points from 50% that is graded only because it is within chance says "(too few verdicts to tell)".

### Examples

- **`examples/backtest_persuade/` and `examples/backtest_ukpconvarg/` are back**, as they were in 0.3.0, with their recorded verdicts. Each replay also prints `pairs_minus_alone`: the engine's agreement minus the same judge scoring each text alone, with a paired 90% interval from 1,000 resamples (seed 1): +15.9 points (+10.3 to +21.4) on PERSUADE, resampling essays, and +5.9 (+2.1 to +10.1) on UKPConvArg, resampling arguments within each side. Every figure they printed before is unchanged.
- `examples/backtest_upworthy_300/`: the 300-test Upworthy headline study (Claude Haiku and Opus; plan fixed and timestamped before any call), with its recorded verdicts, the plan and its OpenTimestamps proof. `analyze.py` replays it with `supposing==0.4.0` and no judge calls, and rewrites `results.json` byte for byte.
- Removed `examples/backtest_upworthy/`, the 60-test pilot: its whole-list prompt listed each test's headlines in the archive's file order, which itself predicts clicks, and shuffling it would leave the recorded verdicts with no prompt to match. `examples/backtest_upworthy_300/` replaces it, with the order shuffled for every arm; the pilot's code is kept there unchanged in `pinned_v040/`.

## 0.4.0 (2026-11-25)

### Breaking

- **Saved runs from 0.3.0 and earlier are refused.** A state file (`--state`) or store made before 0.4.0 has no run fingerprint, so opening it raises `RunError` with `code="state_mismatch"` (the CLI exits with that code and the hint "Use a new state file or run id to start fresh") before any call. Nothing is reused or changed in the file; start a new state file, or rerun the old one with 0.3.0.
- **A saved run is refused under a different rubric, prompt or judge** (the same `state_mismatch`), where 0.3.0 silently reused the old verdicts under the new label. Every comparison carries the run's fingerprint (`run_fingerprint`: rubric text, system prompt and prompt layout, context and examples, judge name and model, order mode, text cut), and `Ranking.fingerprint` reports it. `RunError` has `code` and `hint`.
- **Naming the judge in Python:** `rank(judge=...)` is the preferred argument and takes the same strings as the command line (`quick`, `balanced`, `thorough`, an OpenRouter model id, `mock`, `claude_cli`, ...), a `Provider` or a judge function; `provider=` and `model=` still work and `judge=` wins when both are given. `rank(model=)` now defaults to none: OpenRouter still uses `DEFAULT_MODEL`, and `claude_cli` gets its own default (before, it was handed the OpenRouter id). An unknown judge string raises `RunError` (`invalid_judge`) with a suggestion.
- **Ranges for items with fewer than three verdicts are the whole leaderboard** (rank 1 to n, the whole rating span, `few_verdicts: true`), where before an item with no verdicts could show the narrowest range on the board. Two items with two verdicts no longer read "clearly first".
- **Connection failures to a local judge are final.** A refused or timed-out connection to a judge on this machine or a private network (5-second connect timeout) is no longer retried, so a missing Ollama server fails in seconds, with one line saying what to check; public services (OpenRouter, Anthropic) still retry a failed connection, now with the same 5-second connect timeout. `claude_cli` stops at once on a model it does not know.
- No command-line flag was renamed. New flags are listed below.

### Removed

- Removed the PERSUADE, Rapid Fund and UKPConvArg back-test examples (`examples/backtest_persuade/`, `examples/backtest_rapid_fund/`, `examples/backtest_ukpconvarg/`) and their recorded verdicts; ELLIPSE and the Upworthy headline back-tests remain.

### New

- `results(..., max_bootstrap=N)` caps the resamples behind the intervals, for fast, coarser live views of large runs; `n_bootstrap` says how many were used.
- **Customising the judge, in layers.** Each is one optional argument to `rank` and `run_ranking`; the one-line call is unchanged.
  - `context=` (a brief shared by every comparison) and `examples=` (past judgements: `Example(a, b, winner, why=None)` or dicts; `load_examples(path)` reads JSONL) are shown in their own blocks after the rubric. `Item(..., context=)` shows a document's own context beside its text.
  - `prompt=JudgePrompt(system, extra_fields=None, rules=True)` replaces the system prompt with a template using `{rules}` (the built-in rules) and `{output_format}` (the reply contract). It is checked before any call: `{output_format}` is required, unknown placeholders are refused, and leaving out `{rules}` (and so the guard against instructions inside documents) needs `rules=False`. `JudgePrompt.load(path)` reads a template. `SYSTEM_PROMPT` is unchanged and is now built from `INTRO`, `RULES` and `output_format()` in `supposing.judge`.
  - `judge=` takes your own function `fn(a: Item, b: Item, rubric)`, plain or `async`, returning `"A"`, `"B"`, a `Verdict` or a dict with `winner`; it gets the items in the order the library chose, with no prompt to scrape. `judge=` also takes a provider name, an OpenRouter model id or a `Provider`, as `provider=` does.
  - The library still picks the order, parses the verdict and runs the judge checks; the run fingerprint now covers context, examples and the rendered prompt.
- **Extra verdict fields are kept.** Any field of the judge's reply besides winner and reasoning lands in `Comparison.extra` (and `Verdict.extra`); with `JudgePrompt.extra_fields` they are requested and converted to the given type.
- **A `Provider`'s `complete` may be a plain function**: it runs in a worker thread. Before, it had to be `async` and the docs did not say so.
- **`rank()` input:** dicts with `text` (and optionally `id`, `title`, `context`) are accepted; fewer than two items, an empty text or an unknown kind of item raise `RunError` with a clear message (`too_few_items`, `invalid_items`) instead of a numpy error.
- **Adding documents to a ranking works.** Run it again with the same store and the bigger set: `next_action(..., item_ids=...)` keeps planning catch-up rounds until every document has been planned into as many pairs as the others (`games_target`, `behind`), so a new document is judged before it is ranked. The summary says how many documents have too few verdicts to place. Comparisons that name a document no longer in the set are ignored instead of failing.
- `examples/backtest_upworthy/`: `--model` (verdicts kept per model, recorded for Haiku and Opus), `--tests-limit` for running part of a back-test and resuming from the cache, `compare_models.py` for paired differences between models, and `probe_memory.py`, a pre-registered memorisation probe.
- **The judge's reasoning for local runs.** `supposing rank --with-comparisons` prints every judge call with its reasoning after the ranking (or adds `comparisons` to `--json`); `supposing comparisons --state run.db` reads a saved local run. `supposing run --with-comparisons` does the same for a cloud run.
- `supposing pricing` counts a call in bytes (24,000 bytes, about 24,000 characters of English). `--pairing round_robin`, and help for `--pairing` and `--seed`. Ctrl-C says how to continue (with `--state`) or how to make a run resumable. Local `--json` progress counts calls. Both MCP servers report the package version.
- `--max-calls N` and `RankConfig.max_calls`: a hard cap on judge calls for any judge, including ones that report no price (`claude_cli`, a local model). The estimate counts it, and the run's note says when the cap ended it.
- `--context`, `--examples` and `--system` on `supposing rank` and `supposing run`, and `context` and `examples` on the MCP tools (local and hosted): the engine's layers for telling the judge more. `--max-calls` is for `supposing rank`; cloud runs are capped with `--max-cost`.

### Changed

- **Free local judges start without `--yes`.** `mock`, `claude_cli` and an `openai_compat` model on your own machine or network (localhost, a `.local` name or a private address) no longer ask before starting. The estimate says what it rests on, and for priced judges gives the input and output tokens.
- **Judge problems fail in seconds, with a hint.** Before a local run, `supposing rank` checks the judge: an OpenRouter or Anthropic key that is refused, a model id that doesn't exist, an `openai_compat` server that can't be reached ("Is Ollama running?") or that doesn't have the model (it lists the ones it has). With no OpenRouter key, the hint names the free judges (`claude_cli`, Ollama, `mock`). `--model` examples fit the judge, and a mistyped `--judge` gets "Did you mean ...?". A saved run refused under a different rubric or judge (`state_mismatch`) is a usage error (exit 2).
- **Input errors say what was found.** "Only 1 item with text in ...", with every skipped file and why (PDF and Word files are read by `supposing run`). Items with identical text are flagged.

## 0.3.0 (2026-11-24)

### New

- **Anonymous usage statistics from the command line, on by default, easy to turn off.** After each `supposing` command, one small event goes to Supposing. It says which command ran, whether it worked, roughly how long it took and how many items it had, which kind of judge it used, and the package, Python and OS versions, with a random id made on your machine. It never contains your texts, titles, file names, paths, rubric, model output, keys, custom model names, hostnames or command-line arguments. The first time, the command prints a short notice and sends nothing. Turn it off with `supposing telemetry off`, `SUPPOSING_TELEMETRY=0` or `DO_NOT_TRACK=1`; it is also off in CI, under pytest, and when output is piped before you have seen the notice. `supposing telemetry status` shows the id and exactly what the last event contained. Using `supposing` as a library, and the MCP server, never send anything. Details: https://app.supposing.app/docs/telemetry/. The exact fields are in `supposing.cli.telemetry_schema`.
- `display_groups(..., live=True)` and `results(..., live=True)` label the groups of a run still going: "1st so far" (or "Top 2 so far"), "Close behind" and one "Still sorting" group for everything below; for top-N runs "2 in the top 5 so far", "Close behind", "Still sorting". The group shape is unchanged.
- `examples/backtest_ukpconvarg/`: a pre-registered back-test against crowd convincingness judgements on 140 arguments (UKPConvArg1, CC BY 4.0), with its recorded verdicts.
- `examples/backtest_ellipse/`: the essay benchmark (100 ELLIPSE essays, two trained raters), reproducible from the public engine; the recorded verdicts replay with no judge calls. `examples/backtest_persuade/`: the same design on 100 PERSUADE 2.0 essays, with its recorded verdicts.
- `examples/backtest_upworthy/`: a pre-registered back-test on 60 Upworthy headline A/B tests (CC BY 4.0, fetched from OSF): the engine ranks each test's headlines and is compared with real click-through, against length, scoring each headline alone and ranking the whole list in one prompt. Recorded verdicts replay with no judge calls.

### Changed

- An empty reply is no longer retried inside the OpenRouter, OpenAI-compatible and Anthropic providers: it was a paid call. `judge_pair` makes at most two calls, the second only when the first reply is empty or unreadable (`READ_ATTEMPTS`). `Verdict.attempts` counts them, and `Verdict.completion` carries the usage and cost summed over all of them.

## 0.2.0 (2026-11-23)

### Breaking

- **The judge is one `--judge` value.** `supposing rank` and `supposing run` take `--judge quick|balanced|thorough|<OpenRouter model id>`, default `quick`; on your own machine also `mock`, `claude_cli`, `anthropic` and `openai_compat`. `--provider` is gone, and `--model` only picks the model of a `claude_cli`, `anthropic` or `openai_compat` judge.
- **`supposing.cloud`:** `runs.create` and `runs.estimate` take `judge=` (the same values, or a `{provider, model}` object) instead of `provider=` and `model=`.
- **Each pair is judged once by default** (`RankConfig.both_orders=False`), with a random text shown first, so position bias averages out of the ranking. Runs make half the calls: 8 rounds are 4 calls per document. `both_orders=True` (`--both-orders`, MCP `both_orders`) judges every pair twice, as before; `--one-order` is gone.
- The judge check "Same winner in both orders" appears only when pairs were judged in both orders; one-order runs have no `order` check.
- **`Rubric` is a name and a text.** `Criterion`, criteria, weights, `instructions` and JSON rubric files are gone. The text goes into the prompt as written; write weights and instructions into it as sentences. `--rubric` takes the text or the path of a `.md` or `.txt` file (no `@`).
- **MCP:** `judge` is a string (a level, a model id, or locally `mock` or `claude_cli`), not a `{provider, model}` object.

### New

- **Judge levels** `quick`, `balanced` and `thorough`, the same as the web app; `supposing.cloud.LEVELS` and `parse_judge`. `supposing models` (and `Client.models()`) lists the judges with their price per call and, with `--dataset`, for a run.
- **Samples:** `supposing samples`, and `supposing rank --sample <id>` ranks a built-in sample with its own rubric. MCP: `list_samples`, and `rank_documents(sample=...)`, which in cloud mode opens the sample's stored ranking, free. `Client.open_sample()`.
- **Backtest:** `backtest(leaderboard, outcomes)` says how well a ranking agrees with past decisions (AUC and top-k overlap, each with a 90% interval over items, and one sentence). `tune(items, outcomes, rubrics, provider)` picks the rubric that best predicts past decisions on a train split, keeping the base unless a candidate beats it by more than chance, then measures base and choice once on held-out items. With `train_test_split`, `decided_pairs` and `planned_tune_calls`.
- `display_groups(leaderboard, top_n)` and `results()["groups"]` (also `Ranking.groups`): one rule for showing a ranking. Top-N runs split into settled (a top-N chance of 95% or more), close calls (the contiguous span from the first to the last item with a 5-95% chance) and one out group; full rankings split into clear tiers. `supposing rank` prints the groups as headings.
- `supposing rank`, `run` and `datasets push` read JSONL, JSON and CSV files, one item per row (`--text-field`, `--id-field`, `--title-field`, `--metadata-field`); `run` and `datasets push` also send XLSX through the API's import and upload folders of PDF and Word files (`--redact`).
- `supposing --version`. MCP tools on `rank_documents` and `compare_options`: `both_orders`.

### Changed

- The top-N verdict sentence counts the same groups as `display_groups`, and no longer appends a tier count. It fixes a display rule, used elsewhere, that let close calls swallow 38 of 40 items.
- "First-shown text wins" is no longer graded caution or poor for a gap from 50% that chance alone often gives (within 1.96 or 2.58 standard errors).
- `supposing run --dry-run` prices a run even before the workspace can pay for it, and says what is missing (`can_start`, `blocked_by` in `--json`). Hosted hints never suggest the mock judge.
- `supposing pricing`: a call unit is everything the judge reads (both items, the rubric and our instructions).

## 0.1.0 (2026-11-22)

First public release.

- `rank` and `run_ranking`: pairwise tournaments with an LLM judge, Bradley-Terry ratings and 90% bootstrap intervals on rating and rank.
- Swiss, random and round-robin pairing; both-order judging to cancel position bias; top-N runs that stop when the cut is settled.
- `supposing.ranking`: the run as a pure state machine (`next_action`, `plan_round`, `results`) for job queues and many workers.
- Plain-words results: `summarize` (the verdict sentence), `tiers`, and graded judge checks in `diagnostics["reliability"]`.
- `Rubric`: criteria with weights and judge instructions, saved as Markdown or JSON.
- Providers: OpenRouter, Anthropic, any OpenAI-compatible API, the local Claude Code CLI, and a free mock judge.
- Resumable runs in one SQLite file (`SQLiteStore`).
- `max_cost_usd` is a hard spend cap: no call starts that could take spend past it.
- `supposing.samples`: two sample datasets we wrote (twelve short stories; thirty invented grant applications).
- `supposing` command line: `rank` a folder locally, or `run` it on Supposing Cloud.
- `supposing.cloud`: a Python client for the Supposing Cloud API.
- `supposing mcp`: a stdio MCP server for coding agents (`uvx "supposing[mcp]" mcp`).
