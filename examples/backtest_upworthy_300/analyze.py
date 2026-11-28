"""Frozen analysis of the Upworthy confirmatory study (pre-registered 2026-11-25). No judge calls.

    python analyze.py                    # the real analysis; writes results.json
    python analyze.py --synthetic DIR    # the same code on DIR/tests.json, DIR/verdicts-<model>.json, DIR/probe.json

Real mode refuses to run while store/RUNNING exists, or before store/RUN_COMPLETE.json (or store/RUN_STOPPED.json,
which declares a stopped run's prefix) exists. It reads the exported verdict files (run.py --export) and the
outcome file, and checks that the tests and headlines are the registered ones.

Synthetic tests.json: [{"test": id, "date": "YYYY-MM-DD", "arms": [{"id", "headline", "impressions", "clicks"}]}],
in run order. Verdict and probe files have the export format (see run.py).

Registered rules (knowledge/research/2026-11-25-upworthy-confirmatory-preregistration.md):
- primary metric: pairwise agreement over the significantly different pairs (two-proportion z, p < 0.01) of the
  tests analysed, pooled; a method's tie counts half;
- H1 engine - alone (each model), H2 opus engine - haiku engine, H3 engine - whole list (each model): paired
  differences on the same tests; 90% interval from 1,000 bootstrap resamples of tests (random.Random(1), the same
  resamples for every method and model); a hypothesis holds if the interval's lower end is above zero;
- interval ends: sorted resample values at int(0.05 n) and int(0.95 n) - 1 (n = 1,000: the 51st and 950th);
  the stricter reading uses the 98% interval, int(0.01 n) and int(0.99 n) - 1; "held" keeps the 90% meaning;
- primary: H1 opus and H2; secondary: H1 haiku, H3 haiku, H3 opus;
- headlines are in the presented order (sample.json: a seeded shuffle of the archive's order), which decides the
  top-pick tie rule; baselines: longer first, and earlier in the archive file first (the id's suffix);
- a headline with no readable single score scores 0 (below the 1-10 scale, tied last); a list reply's missing
  headlines, or a test with no readable list, rank tied last (the pilot's rule); a given-up pairwise comparison
  is not a verdict and is left out of the engine's fit.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import study
from supposing import Item

common, bt = study.common, study.bt
METHODS = ("engine", "alone", "list")


def nan() -> float:
    return float("nan")


def agreement(tests: list[dict], score: dict[str, float], keep=None) -> float:
    right = total = 0.0
    for t in tests:
        for w, lose in t["pairs"]:
            if keep is not None and not keep(w, lose):
                continue
            d = score[w] - score[lose]
            right += 1.0 if d > 0 else 0.5 if d == 0 else 0.0
            total += 1
    return right / total if total else nan()


def top_pick(tests: list[dict], score: dict[str, float]) -> float:
    return bt.measures(tests, score)[0]


def mean_spearman(tests: list[dict], score: dict[str, float]) -> float:
    return bt.measures(tests, score)[1]


def iv(vals: list[float], level: float = 0.90) -> list[float]:
    v = sorted(x for x in vals if x == x)
    if not v:
        return [nan(), nan()]
    tail = (1 - level) / 2
    return [round(v[int(round(tail * 100)) * len(v) // 100], 4), round(v[int(round((1 - tail) * 100)) * len(v) // 100 - 1], 4)]


def resamples(tests: list[dict]) -> list[list[dict]]:
    rng = random.Random(study.BOOT_SEED)
    return [[rng.choice(tests) for _ in tests] for _ in range(study.BOOT_N)]


def stat(fn, tests, samples, *scores, **kw) -> dict:
    point = fn(tests, *scores, **kw)
    return {"point": round(point, 4), "ci90": iv([fn(s, *scores, **kw) for s in samples])}


def diff(tests, samples, a, b, keep=None) -> dict:
    point = agreement(tests, a, keep) - agreement(tests, b, keep)
    vals = [agreement(s, a, keep) - agreement(s, b, keep) for s in samples]
    ok = [v for v in vals if v == v]
    lo_hi, strict = iv(vals), iv(vals, 0.98)
    return {"diff": round(point, 4), "ci90": lo_hi, "share_above_0": round(sum(v > 0 for v in ok) / len(ok), 3),
            "lower_end_above_0": bool(lo_hi[0] > 0), "ci98": strict, "holds_at_98": bool(strict[0] > 0)}


def scores_for(tests: list[dict], rec: dict) -> dict[str, dict[str, float]]:
    engine: dict[str, float] = {}
    for t in tests:
        items = [Item(id=a["id"], text=a["headline"]) for a in t["arms"]]
        verdicts = rec["pairwise"].get(t["test"], [])
        fitted = common.ratings_from(items, verdicts, study.SEED) if verdicts else {}
        engine.update({a["id"]: float(fitted.get(a["id"], 0.0)) for a in t["arms"]})
    alone = {a["id"]: float(rec["score_alone_1to10"].get(a["id"], 0)) for t in tests for a in t["arms"]}
    listed: dict[str, float] = {}
    for t in tests:
        order = rec["list_ranking"].get(t["test"], [])
        k = len(t["arms"])
        for i, a in enumerate(t["arms"]):
            listed[a["id"]] = float(k - order.index(i + 1)) if (i + 1) in order else 0.0
    return {"engine": engine, "alone": alone, "list": listed}


def with_outcomes(arms: list[dict]) -> list[dict]:
    return [{**a, "ctr": a["clicks"] / a["impressions"]} for a in arms]


def real_tests(n_tests: list[str]) -> list[dict]:
    store = study.STORE
    if (store / "RUNNING").exists():
        raise SystemExit("A runner is active (store/RUNNING): no look at outcomes while calls run.")
    if not ((store / "RUN_COMPLETE.json").exists() or (store / "RUN_STOPPED.json").exists()):
        raise SystemExit("The run is not complete and no stop has been declared (store/RUN_STOPPED.json).")
    sample = study.load_sample()
    order = [t["test"] for t in sample["tests"]]
    if n_tests != order[:len(n_tests)]:
        raise SystemExit("The verdict files do not hold a prefix of the seeded order.")
    study.bt.fetch = lambda url, path, sha256=None: common.fetch(study.URL, study.DATA, study.SHA256)
    pool = {t["test"]: t for t in bt.eligible()}
    dates: dict[str, str] = {}
    for r in csv.DictReader(study.DATA.open(encoding="utf-8")):
        tid = r["clickability_test_id"]
        if tid in pool:
            dates[tid] = min(dates.get(tid, "9999"), r["created_at"][:10])
    out = []
    for s in sample["tests"][:len(n_tests)]:
        t = pool[s["test"]]
        by_id = {a["id"]: a for a in t["arms"]}
        if sorted((a["id"], a["headline"]) for a in t["arms"]) != sorted((a["id"], a["headline"]) for a in s["arms"]):
            raise SystemExit("Test %s differs from the registered sample." % s["test"])
        arms = [by_id[a["id"]] for a in s["arms"]]  # the presented (shuffled) order, as every arm saw it
        out.append({"test": t["test"], "date": dates[t["test"]], "arms": arms})
    return out


def names_upworthy(reply: str) -> bool:
    return "upworthy" in reply.lower()


def claims_recognition(reply: str) -> bool:
    return reply.strip().lstrip("*#>-_ \"'`").lower().startswith("yes")


def analyse(tests: list[dict], recs: dict[str, dict], probe: dict) -> dict:
    for t in tests:
        t["arms"] = with_outcomes(t["arms"])
        t["pairs"] = bt.significant_pairs(t["arms"])
    samples = resamples(tests)
    sc = {m: scores_for(tests, recs[m]) for m in study.MODELS}
    length = {a["id"]: float(len(a["headline"])) for t in tests for a in t["arms"]}
    file_first = {a["id"]: -float(a["id"].rsplit("-", 1)[1]) for t in tests for a in t["arms"]}  # earlier in file
    for m in study.MODELS:  # the pooled agreement here is the pinned pilot metric
        for meth in METHODS:
            if sum(len(t["pairs"]) for t in tests):
                assert abs(agreement(tests, sc[m][meth]) - bt.measures(tests, sc[m][meth])[2]) < 1e-12

    out: dict = {"tests": len(tests), "headlines": sum(len(t["arms"]) for t in tests),
                 "significant_pairs": sum(len(t["pairs"]) for t in tests),
                 "chance": {"pairwise": 0.5, "top_pick": round(sum(1 / len(t["arms"]) for t in tests) / len(tests), 4),
                            "spearman": 0.0}}
    out["calls"] = {m: {"pairwise_verdicts": sum(len(v) for v in recs[m]["pairwise"].values()),
                        "score_alone": len(recs[m]["score_alone_1to10"]), "list": len(recs[m]["list_ranking"]),
                        "failures": recs[m].get("failures", {})} for m in study.MODELS}
    methods: dict = {}
    for m in study.MODELS:
        for meth in METHODS:
            s = sc[m][meth]
            methods["%s %s" % (m, meth)] = {"pairwise": stat(agreement, tests, samples, s),
                                             "top_pick": stat(top_pick, tests, samples, s),
                                             "spearman": stat(mean_spearman, tests, samples, s)}
    methods["longer first"] = {"pairwise": stat(agreement, tests, samples, length),
                               "top_pick": stat(top_pick, tests, samples, length),
                               "spearman": stat(mean_spearman, tests, samples, length)}
    methods["earlier in the archive file first"] = {"pairwise": stat(agreement, tests, samples, file_first),
                                                     "top_pick": stat(top_pick, tests, samples, file_first),
                                                     "spearman": stat(mean_spearman, tests, samples, file_first)}
    out["methods"] = methods

    hyp = {}
    for m in study.MODELS:
        hyp["H1 %s: engine - alone" % m] = diff(tests, samples, sc[m]["engine"], sc[m]["alone"])
    hyp["H2: opus engine - haiku engine"] = diff(tests, samples, sc["opus"]["engine"], sc["haiku"]["engine"])
    for m in study.MODELS:
        hyp["H3 %s: engine - list" % m] = diff(tests, samples, sc[m]["engine"], sc[m]["list"])
    for k, v in hyp.items():
        v["held"] = v.pop("lower_end_above_0")
        v["role"] = "primary" if k in ("H1 opus: engine - alone", "H2: opus engine - haiku engine") else "secondary"
    out["hypotheses"] = hyp

    desc = {"opus alone - haiku alone": diff(tests, samples, sc["opus"]["alone"], sc["haiku"]["alone"]),
            "opus list - haiku list": diff(tests, samples, sc["opus"]["list"], sc["haiku"]["list"])}
    for m in study.MODELS:
        desc["%s list - alone" % m] = diff(tests, samples, sc[m]["list"], sc[m]["alone"])
        desc["%s engine - longer first" % m] = diff(tests, samples, sc[m]["engine"], length)
    for v in desc.values():
        for k in ("lower_end_above_0", "ci98", "holds_at_98"):
            v.pop(k)
    out["descriptive_differences_not_claims"] = desc

    mem: dict = {"probe": {}, "split_by_named_upworthy": {}, "split_by_date": {}}
    for m in study.MODELS:
        replies = probe.get("replies", {}).get(m, {})
        named = {i: names_upworthy(r) for i, r in replies.items()}
        mem["probe"][m] = {"asked": len(replies), "names_upworthy": sum(named.values()),
                           "claims_recognition": sum(claims_recognition(r) for r in replies.values())}
        groups = {
            "named": lambda w, lose, named=named: any(named.get(h) for h in (w, lose) if h in named),
            "not named": lambda w, lose, named=named: bool([h for h in (w, lose) if h in named]) and not any(
                named.get(h) for h in (w, lose) if h in named),
        }
        split: dict = {}
        for g, keep in groups.items():
            split[g] = {"pairs": sum(keep(w, lose) for t in tests for w, lose in t["pairs"])}
            for meth in METHODS:
                split[g][meth] = stat(agreement, tests, samples, sc[m][meth], keep=keep)
        for meth in METHODS:
            s = sc[m][meth]
            point = agreement(tests, s, groups["named"]) - agreement(tests, s, groups["not named"])
            vals = [agreement(x, s, groups["named"]) - agreement(x, s, groups["not named"]) for x in samples]
            split["named - not named, %s" % meth] = {"diff": round(point, 4) if point == point else None,
                                                     "ci90": iv(vals)}
        mem["split_by_named_upworthy"][m] = split
    early = [t for t in tests if t["date"] < study.DATE_SPLIT]
    late = [t for t in tests if t["date"] >= study.DATE_SPLIT]
    se, sl = (resamples(early) if early else []), (resamples(late) if late else [])
    for m in study.MODELS:
        d: dict = {"before %s" % study.DATE_SPLIT: {"tests": len(early), "pairs": sum(len(t["pairs"]) for t in early)},
                   "from %s" % study.DATE_SPLIT: {"tests": len(late), "pairs": sum(len(t["pairs"]) for t in late)}}
        for meth in METHODS:
            s = sc[m][meth]
            d["before %s" % study.DATE_SPLIT][meth] = stat(agreement, early, se, s) if early else None
            d["from %s" % study.DATE_SPLIT][meth] = stat(agreement, late, sl, s) if late else None
            if early and late:
                vals = [agreement(b, s) - agreement(a, s) for a, b in zip(se, sl, strict=True)]
                d["later - earlier, %s" % meth] = {"diff": round(agreement(late, s) - agreement(early, s), 4),
                                                   "ci90": iv(vals)}
        mem["split_by_date"][m] = d
    out["memorisation"] = mem
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", type=Path)
    args = ap.parse_args()
    src = args.synthetic or study.HERE
    recs = {m: json.loads((src / ("verdicts-%s.json" % m)).read_text()) for m in study.MODELS}
    if recs["haiku"]["tests"] != recs["opus"]["tests"]:
        raise SystemExit("The two models' verdict files cover different tests.")
    probe = json.loads((src / "probe.json").read_text()) if (src / "probe.json").exists() else {}
    if args.synthetic:
        tests = [t for t in json.loads((src / "tests.json").read_text()) if t["test"] in set(recs["haiku"]["tests"])]
    else:
        tests = real_tests(recs["haiku"]["tests"])
    out = analyse(tests, recs, probe)
    out["mode"] = "synthetic" if args.synthetic else "real"
    (src / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["hypotheses"], indent=1))


if __name__ == "__main__":
    main()
