# Upworthy headlines: 300 A/B tests

Can an LLM judge tell which headline got more clicks in a real A/B test, and does it matter how it is asked?
Claude Opus and Claude Haiku ranked the headlines of 300 Upworthy A/B tests in three ways, with the question
"Which headline would more people click?" and the headline text only:

1. **Pairs**: the engine's defaults (8 Swiss rounds, each pair judged once), fitted into one ranking.
2. **Whole list**: one prompt holds all of a test's headlines and asks for a ranking.
3. **Scored alone**: each headline scored from 1 to 10 on its own.

The sample, the hypotheses and the analysis were fixed and timestamped before any call to a model, and the study
was run once. Every judge saw each test's headlines in a seeded shuffle of the archive's order, because the
archive's file order predicts clicks.

## Replay (no model calls)

```sh
git clone https://github.com/simulplatform-ai/supposing
cd supposing/examples/backtest_upworthy_300
uv run --no-project --with supposing==0.4.0 python analyze.py
```

It downloads the archive's confirmatory file from OSF (about 67 MB, checked by SHA-256, cached in
`~/.cache/upworthy-confirmatory/`), checks that the tests and headlines are the registered ones, replays the
recorded verdicts and rewrites `results.json` byte for byte. Two replays on 2026-11-28 took 6 and 10.5 minutes (the first from a clean clone
with empty caches, download included), most of it the bootstrap. `--no-project` matters inside a clone: without it uv installs the clone's own version of the engine
instead of 0.4.0.

## Results

Agreement with real clicks: of the 1,188 pairs of headlines whose click rates clearly differ (two-proportion test,
p < 0.01), the share each method put in the same order as the clicks. 90% intervals from 1,000 resamples of tests.

| Way of asking | Claude Opus | Claude Haiku | Calls per model |
|---|---|---|---|
| Pairs | 77.3% | 66.3% | 5,672 |
| Whole list in one prompt | 75.4% | 63.4% | 300 |
| Each headline scored alone | 70.9% | 61.3% | 1,499 |

Differences, paired on the same tests:

| Hypothesis | Difference (points) | 90% interval | Held |
|---|---|---|---|
| H1 Opus: pairs minus scored alone (primary) | +6.4 | +4.0 to +9.0 | yes, also at 98% |
| H2: Opus pairs minus Haiku pairs (primary) | +10.9 | +8.4 to +13.9 | yes, also at 98% |
| H1 Haiku: pairs minus scored alone | +5.1 | +2.4 to +7.7 | yes, also at 98% |
| H3 Haiku: pairs minus whole list | +2.9 | +0.2 to +6.1 | at 90%, not at 98% |
| H3 Opus: pairs minus whole list | +1.9 | -0.2 to +4.2 | no |

Five differences were tested, with no correction for testing five. Baselines with no model: a random order scores
50%, longer headline first 55.4%, and earlier in the archive's file first 59.8% (711 of 1,188). Every reply was
readable and no comparison was dropped. `results.json` also holds top pick, Spearman, and the memorisation probe
and date splits.

## Files

| File | What it is |
|---|---|
| `2026-11-25-upworthy-confirmatory-preregistration.md` | The plan, as committed before any call. Its `[[...]]` links name notes in the company's knowledge base that are not published here. |
| `2026-11-25-upworthy-confirmatory-preregistration.md.ots` | Its [OpenTimestamps](https://opentimestamps.org) proof, upgraded on 2026-11-28 to Bitcoin attestations (blocks 977570 and 977592): `ots verify` on the two files |
| `study.py` | Constants, the pinned v0.4.0 code and the registered sample |
| `prepare.py` | Drew the sample (run once, before the plan was committed) |
| `run.py` | Ran the judges with `claude_cli` (needs the Claude Code command line and makes calls) |
| `analyze.py` | The frozen analysis: writes `results.json` |
| `pinned_v040/` | The 0.4.0 example scripts the study calls, byte for byte (`SHA256SUMS`) |
| `sample.json`, `test-ids.txt`, `probe-ids.txt` | The 300 tests in run order, their headlines in the presented order, and the 300 probed headlines; no click data |
| `verdicts-haiku.json`, `verdicts-opus.json` | Every recorded verdict, score and list ranking |
| `probe.json` | The memorisation probe's replies |
| `results.json` | The output of `analyze.py` |
| `store/RUN_COMPLETE.json` | The marker the runner wrote when every block finished; `analyze.py` refuses to run without it |

The engine's SQLite stores (every comparison with its raw reply) are not included.

## Data and licence

The [Upworthy Research Archive](https://upworthy.natematias.com/) is licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The confirmatory file is
`upworthy-archive-confirmatory-packages-03.12.2020.csv`, downloaded from <https://osf.io/download/vy8mj/>.
`sample.json` holds headline text from the archive, under the same licence.

Matias, J. N., Munger, K., Le Quere, M. A., and Ebersole, C. (2021). The Upworthy Research Archive, a time series of
32,487 experiments in U.S. media. *Scientific Data*. <https://doi.org/10.1038/s41597-021-00934-7>
