"""Runner for the Upworthy confirmatory study. Judges the registered sample; never reads click data.

    python run.py --concurrency 4      # run or resume: blocks of 10 tests in seeded order, then the probe
    python run.py --export             # write verdicts-<model>.json and probe.json from the store (no calls)
    touch store/PAUSE                  # the runner stops cleanly at the next block boundary

Order: for each block of 10 tests in the seeded order, every arm (engine pairwise, score each alone, whole list)
for both models (haiku, opus) is finished before the next block starts, so any stop leaves a complete prefix of
blocks. After the last block, the cold-recognition probe (300 headlines, both models).

Resumable: pairwise verdicts are in the engine's SQLite store (one commit per verdict); single scores and list
rankings in the pinned example's JSON caches (rewritten on each verdict); probe replies in probe-<model>.json
(rewritten on each reply). A restart skips everything already decided, including calls that were given up as
unreadable (recorded in failed-<arm>-<model>.json).

Failures: a rate-limited or failed CLI call is retried with back-off (30 s doubling to 15 min, up to 6 h in all)
and is never recorded as a verdict. Unreadable replies are handled exactly as in the pilot code: the engine asks
again and gives a comparison up after 3 attempts; a single score is asked up to 3 times; a list up to 2 times.

Service messages: every reply with no "{" (other than probe replies) is logged, first 200 characters, to
store/replies-without-json.jsonl. After each block, if for either model the block has 3 or more unreadable single
scores, 2 or more unreadable lists, 5 or more given-up comparisons or any pairwise run error, the runner writes
store/PAUSE and stops before the next block so the replies can be read. Each block end also copies the store to
~/.cache/upworthy-confirmatory/store-backup/. Every calls.jsonl line carries prompt and completion tokens.

No interim look: this file never opens the outcome file (the pinned functions that could are replaced with ones
that raise), prints only call counts, and analyze.py refuses to run while store/RUNNING exists or before
store/RUN_COMPLETE.json (or a declared prefix, store/RUN_STOPPED.json) exists.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import study
from supposing import Item, RankConfig, RunError, SQLiteStore, __version__
from supposing.providers.base import ProviderError
from supposing.providers.claude_cli import ClaudeCLIProvider

common, bt = study.common, study.bt


def _no_outcomes(*_a, **_k):
    raise RuntimeError("the runner never reads the outcome file")


bt.eligible = bt.fetch = common.fetch = _no_outcomes

STORE = study.STORE
MAX_WAIT_S = 6 * 3600
MAX_CONCURRENCY = 6
BACKUP = Path.home() / ".cache" / "upworthy-confirmatory" / "store-backup"
# Per block and model, at or above which the runner pauses for the replies to be read (service messages are
# failed calls, not answers): unreadable single scores, unreadable lists, given-up comparisons, pairwise run errors.
THRESHOLDS = {"alone_unreadable": 3, "list_unreadable": 2, "pairwise_given_up": 5, "pairwise_run_errors": 1}
BLOCK_FLAGS: dict[str, dict[str, int]] = {}


class Outage(Exception):
    """The CLI kept failing for MAX_WAIT_S, or failed for good: stop the whole run (it resumes later). Not a
    ProviderError, so the engine does not count it as an attempt on a comparison."""


def now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(event: dict) -> None:
    STORE.mkdir(parents=True, exist_ok=True)
    with (STORE / "session-log.jsonl").open("a") as f:
        f.write(json.dumps({"t": now(), **event}) + "\n")


class Counter:
    """Call counts only: completed CLI calls and failed attempts, by model and arm. Persisted in calls.jsonl."""

    def __init__(self) -> None:
        self.ok: dict[str, int] = {}
        self.err: dict[str, int] = {}
        self.path = STORE / "calls.jsonl"

    def add(self, model: str, arm: str, ok: bool, c=None) -> None:
        key = "%s/%s" % (model, arm)
        (self.ok if ok else self.err)[key] = (self.ok if ok else self.err).get(key, 0) + 1
        line = {"t": now(), "model": model, "arm": arm, "ok": ok, "ms": getattr(c, "latency_ms", None),
                "prompt_tokens": getattr(c, "prompt_tokens", None),
                "completion_tokens": getattr(c, "completion_tokens", None)}
        with self.path.open("a") as f:
            f.write(json.dumps(line) + "\n")


class Guarded:
    """claude_cli with a global concurrency gate and long back-off. Same name and model as the plain provider,
    so the engine's run fingerprint is unchanged."""

    name = "claude_cli"

    def __init__(self, model: str, arm: str, gate: asyncio.Semaphore, counter: Counter):
        self.inner = ClaudeCLIProvider(model)
        self.model, self.arm, self.gate, self.counter = model, arm, gate, counter

    async def complete(self, system: str, user: str):
        delay, waited = 30, 0
        while True:
            async with self.gate:
                try:
                    c = await self.inner.complete(system, user)
                    self.counter.add(self.model, self.arm, True, c)
                    if "{" not in c.text and self.arm != "probe":  # possibly a service message, not an answer
                        with (STORE / "replies-without-json.jsonl").open("a") as f:
                            f.write(json.dumps({"t": now(), "model": self.model, "arm": self.arm,
                                                "reply": c.text[:200]}) + "\n")
                    return c
                except ProviderError as exc:
                    self.counter.add(self.model, self.arm, False)
                    log({"event": "provider_error", "model": self.model, "arm": self.arm,
                         "retryable": exc.retryable, "fatal": exc.fatal, "error": str(exc)[:200]})
                    if not exc.retryable or waited >= MAX_WAIT_S:
                        raise Outage(str(exc)) from exc
            await asyncio.sleep(delay)
            waited += delay
            delay = min(delay * 2, 900)

    async def close(self) -> None:
        await self.inner.close()


def resolved_models() -> dict:
    """One non-study call per model ("Reply with ok.") to record what the CLI's aliases resolve to."""
    out = {"cli": subprocess.run(["claude", "--version"], capture_output=True, text=True).stdout.strip()}
    for m in study.MODELS:
        p = ClaudeCLIProvider(m)
        r = subprocess.run(p.args("Answer briefly."), input="Reply with ok.", capture_output=True, text=True,
                           cwd=p._cwd, timeout=600)
        try:
            out[m] = sorted((json.loads(r.stdout).get("modelUsage") or {}).keys())
        except json.JSONDecodeError:
            out[m] = ["unreadable"]
    return out


def jload(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


async def pairwise_test(t: dict, model: str, provider, conc: int) -> None:
    items = [Item(id=a["id"], text=a["headline"]) for a in t["arms"]]
    errs_path = STORE / ("failed-pairwise-%s.json" % model)
    if t["test"] in jload(errs_path, {}):
        return
    try:
        await common.judge_pairs(items, study.RUBRIC, provider, RankConfig(seed=study.SEED),
                                 STORE / ("pairwise-%s.db" % model), "%s-%s" % (model, t["test"]), conc)
    except RunError as exc:  # a round in which every comparison was given up: keep what was decided, move on
        BLOCK_FLAGS.setdefault(model, {}).setdefault("pairwise_run_errors", 0)
        BLOCK_FLAGS[model]["pairwise_run_errors"] += 1
        errs = jload(errs_path, {})
        errs[t["test"]] = str(exc)[:300]
        errs_path.write_text(json.dumps(errs, indent=0))
        log({"event": "pairwise_run_error", "model": model, "test": t["test"], "error": str(exc)[:200]})


async def alone_block(block: list[dict], model: str, provider, conc: int) -> None:
    cache = STORE / ("alone-%s.json" % model)
    failed_path = STORE / ("failed-alone-%s.json" % model)
    failed = set(jload(failed_path, []))
    items = [Item(id=a["id"], text=a["headline"]) for t in block for a in t["arms"] if a["id"] not in failed]
    got = await common.score_alone(items, study.RUBRIC, provider, 10, cache, conc)  # pinned: 3 tries per headline
    newly = [it.id for it in items if it.id not in got]
    BLOCK_FLAGS.setdefault(model, {})["alone_unreadable"] = len(newly)
    if newly:
        failed_path.write_text(json.dumps(sorted(failed | set(newly)), indent=0))
        log({"event": "alone_unreadable", "model": model, "ids": newly})


async def list_block(block: list[dict], model: str, provider) -> None:
    cache = STORE / ("list-%s.json" % model)
    failed_path = STORE / ("failed-list-%s.json" % model)
    failed = set(jload(failed_path, []))
    todo = [{"test": t["test"], "arms": t["arms"]} for t in block if t["test"] not in failed]
    got = await bt.rank_list(todo, provider, cache)  # pinned: the pilot's prompt, 2 tries per test
    newly = [t["test"] for t in todo if t["test"] not in got]
    BLOCK_FLAGS.setdefault(model, {})["list_unreadable"] = len(newly)
    if newly:
        failed_path.write_text(json.dumps(sorted(failed | set(newly)), indent=0))
        log({"event": "list_unreadable", "model": model, "tests": newly})


async def probe(sample: dict, gate, counter: Counter) -> None:
    heads = {a["id"]: a["headline"] for t in sample["tests"] for a in t["arms"]}
    for model in study.MODELS:
        path = STORE / ("probe-%s.json" % model)
        replies: dict[str, str] = jload(path, {})
        provider = Guarded(model, "probe", gate, counter)

        async def ask(i: str, provider=provider, replies=replies, path=path) -> None:
            replies[i] = (await provider.complete(study.PROBE_SYSTEM, study.PROBE_QUESTION % heads[i])).text
            path.write_text(json.dumps(replies, indent=0))

        await asyncio.gather(*(ask(i) for i in sample["probe_ids"] if i not in replies))
        print("probe %s: %d/%d replies" % (model, len(replies), len(sample["probe_ids"])), file=sys.stderr)


async def run(conc: int) -> None:
    sample = study.load_sample()
    STORE.mkdir(parents=True, exist_ok=True)
    lock = STORE / "RUNNING"
    if lock.exists():
        raise SystemExit("store/RUNNING exists: another runner may be active (pid %s)" % lock.read_text().strip())
    lock.write_text(str(os.getpid()))
    try:
        assert __version__ == study.ENGINE_VERSION, __version__
        log({"event": "start", "engine": __version__, "concurrency": conc, "resolved": resolved_models()})
        gate, counter = asyncio.Semaphore(conc), Counter()
        done_path = STORE / "blocks-done.json"
        done = jload(done_path, [])
        all_blocks = study.blocks(sample["tests"])
        started = time.monotonic()
        for b, block in enumerate(all_blocks):
            if b in [d["block"] for d in done]:
                continue
            if (STORE / "PAUSE").exists():
                log({"event": "paused", "before_block": b})
                print("paused before block %d (store/PAUSE)" % b, file=sys.stderr)
                return
            if not done and b == 0:
                print("first study call starting %s" % now(), file=sys.stderr, flush=True)
            BLOCK_FLAGS.clear()
            jobs = []
            for model in study.MODELS:
                pp = Guarded(model, "pairwise", gate, counter)
                jobs += [pairwise_test(t, model, pp, conc) for t in block]
                jobs.append(alone_block(block, model, Guarded(model, "alone", gate, counter), conc))
                jobs.append(list_block(block, model, Guarded(model, "list", gate, counter)))
            await asyncio.gather(*jobs)
            done.append({"block": b, "tests": [t["test"] for t in block], "t": now(),
                         "calls_ok": dict(counter.ok), "calls_failed": dict(counter.err)})
            done_path.write_text(json.dumps(done, indent=1))
            tripped = []
            for model in study.MODELS:
                st = SQLiteStore(STORE / ("pairwise-%s.db" % model))
                flags = BLOCK_FLAGS.setdefault(model, {})
                flags["pairwise_given_up"] = sum(c.status == "failed" for t in block
                                                 for c in st.load("%s-%s" % (model, t["test"])))
                tripped += ["%s %s=%d" % (model, k, flags.get(k, 0)) for k, lim in THRESHOLDS.items()
                            if flags.get(k, 0) >= lim]
            done[-1]["flags"] = {m: dict(v) for m, v in BLOCK_FLAGS.items()}
            done_path.write_text(json.dumps(done, indent=1))
            shutil.copytree(STORE, BACKUP, dirs_exist_ok=True, ignore=shutil.ignore_patterns("RUNNING"))
            if tripped:
                (STORE / "PAUSE").write_text("thresholds after block %d: %s\n" % (b, ", ".join(tripped)))
                log({"event": "threshold_pause", "block": b, "tripped": tripped})
                print("THRESHOLD after block %d: %s; paused (store/PAUSE)" % (b + 1, ", ".join(tripped)),
                      file=sys.stderr, flush=True)
            n_ok = sum(counter.ok.values())
            print("block %d/%d done: %d tests; %d calls this session (%d failed attempts); %.0f min" % (
                b + 1, len(all_blocks), 10 * len(done), n_ok, sum(counter.err.values()),
                (time.monotonic() - started) / 60), file=sys.stderr, flush=True)
        if len(done) == len(all_blocks):
            if not (STORE / "RUN_COMPLETE.json").exists():
                (STORE / "RUN_COMPLETE.json").write_text(json.dumps({"t": now(), "blocks": len(done)}) + "\n")
            await probe(sample, gate, counter)
            if all(len(jload(STORE / ("probe-%s.json" % m), {})) == study.PROBE_N for m in study.MODELS):
                (STORE / "PROBE_COMPLETE.json").write_text(json.dumps({"t": now()}) + "\n")
        log({"event": "exit", "calls_ok": counter.ok, "calls_failed": counter.err})
    finally:
        lock.unlink(missing_ok=True)


def export() -> None:
    """The store as replayable files: the pilot's verdict format per model, plus the probe."""
    sample = study.load_sample()
    done = {t for d in jload(STORE / "blocks-done.json", []) for t in d["tests"]}
    tests = [t for t in sample["tests"] if t["test"] in done]
    for model in study.MODELS:
        store = SQLiteStore(STORE / ("pairwise-%s.db" % model))
        pairwise, given_up, attempts = {}, 0, 0
        for t in tests:
            comps = store.load("%s-%s" % (model, t["test"]))
            pairwise[t["test"]] = [{"round": c.round, "pair_id": c.pair_id, "a": c.item_a, "b": c.item_b,
                                    "winner": c.winner_item} for c in comps if c.winner_item]
            given_up += sum(c.status == "failed" for c in comps)
            attempts += sum(c.attempts for c in comps)
        ids = {a["id"] for t in tests for a in t["arms"]}
        alone = {k: v for k, v in jload(STORE / ("alone-%s.json" % model), {}).items() if k in ids}
        listed = {k: v for k, v in jload(STORE / ("list-%s.json" % model), {}).items() if k in done}
        out = {"tests": [t["test"] for t in tests], "engine_seed": study.SEED, "pairwise": pairwise,
               "score_alone_1to10": alone, "list_ranking": listed,
               "failures": {"pairwise_given_up": given_up, "pairwise_attempts": attempts,
                            "pairwise_run_errors": jload(STORE / ("failed-pairwise-%s.json" % model), {}),
                            "alone_unreadable": [i for i in jload(STORE / ("failed-alone-%s.json" % model), [])
                                                 if i in ids],
                            "list_unreadable": [i for i in jload(STORE / ("failed-list-%s.json" % model), [])
                                                if i in done]}}
        (study.HERE / ("verdicts-%s.json" % model)).write_text(json.dumps(out, indent=0) + "\n")
    probe = {m: jload(STORE / ("probe-%s.json" % m), {}) for m in study.MODELS}
    (study.HERE / "probe.json").write_text(json.dumps({"ids": sample["probe_ids"], "replies": probe}, indent=1) + "\n")
    print("exported %d tests" % len(tests), file=sys.stderr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.concurrency <= MAX_CONCURRENCY:
        raise SystemExit("concurrency must be 1 to %d" % MAX_CONCURRENCY)
    export() if args.export else asyncio.run(run(args.concurrency))
