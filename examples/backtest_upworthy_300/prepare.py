"""Draw the registered sample (no judge calls). Run once, before the pre-registration is committed.

    python prepare.py     # writes sample.json, test-ids.txt and probe-ids.txt; prints counts and hashes

The pilot's eligibility rule runs verbatim (pinned v0.4.0 backtest.eligible) on the confirmatory file. Only test
ids, headline ids and headline text are written: no impressions, clicks or dates. Each test's headlines are
shuffled with random.Random("20261125:<test id>"); that presented order is used by every arm and the analysis.
"""
from __future__ import annotations

import json
import random

import study

study.bt.fetch = lambda url, path, sha256=None: study.common.fetch(study.URL, study.DATA, study.SHA256)


def main() -> None:
    pool = study.bt.eligible()  # sorted by test id
    assert [t["test"] for t in pool] == sorted(t["test"] for t in pool)
    drawn = random.Random(study.SEED).sample(pool, study.N_TESTS)  # this order is the run order
    tests = []
    for t in drawn:
        arms = [{"id": a["id"], "headline": a["headline"]} for a in t["arms"]]
        # The archive's file order predicts clicks, so every arm sees a seeded shuffle of it (the presented order).
        # Ids keep their file-position suffix.
        random.Random("%d:%s" % (study.SEED, t["test"])).shuffle(arms)
        tests.append({"test": t["test"], "arms": arms})
    heads = sorted(a["id"] for t in tests for a in t["arms"])
    probe = random.Random(study.SEED).sample(heads, study.PROBE_N)
    study.SAMPLE.write_text(json.dumps({"source": study.URL, "source_sha256": study.SHA256, "seed": study.SEED,
                                        "eligible": len(pool), "tests": tests, "probe_ids": probe}, indent=1) + "\n")
    (study.HERE / "test-ids.txt").write_text("".join(t["test"] + "\n" for t in tests))
    (study.HERE / "probe-ids.txt").write_text("".join(i + "\n" for i in probe))
    print(json.dumps({"eligible": len(pool), "tests": len(tests), "headlines": len(heads),
                      "sample_sha256": study.file_sha256(study.SAMPLE),
                      "test_ids_sha256": study.file_sha256(study.HERE / "test-ids.txt"),
                      "probe_ids_sha256": study.file_sha256(study.HERE / "probe-ids.txt")}, indent=1))


if __name__ == "__main__":
    main()
