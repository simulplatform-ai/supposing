"""sp-m1d.49: resuming a saved run after a document was removed or renamed."""
import json

from supposing import SQLiteStore, rank
from supposing.cli import main


def _docs(n):
    return {"d%d" % i: "doc %d [[q=%.2f]]" % (i, i / 10) for i in range(n)}


class Counting:
    name, model = "mock", "mock"

    def __init__(self):
        from supposing.providers import MockProvider
        self.inner, self.seen = MockProvider(), []

    async def complete(self, system, user):
        self.seen.append(user)
        return await self.inner.complete(system, user)

    async def close(self):
        pass


def test_a_removed_item_is_left_out_and_never_judged(tmp_path):
    store = SQLiteStore(tmp_path / "s.db")
    first = rank(_docs(6), "x", judge="mock", store=store, run_id="r", max_calls=2, concurrency=1)
    pending = [c for c in store.load("r") if c.status == "pending"]
    assert first.stopped_by == "call_cap" and pending
    gone = pending[0].item_a
    docs = _docs(6)
    del docs[gone]
    judge = Counting()
    again = rank(docs, "x", judge=judge, store=SQLiteStore(tmp_path / "s.db"), run_id="r")
    assert gone not in {r["item_id"] for r in again.leaderboard}
    assert "no longer in the set (%s)" % gone in (again.note or "")
    assert not any("doc %s " % gone[1:] in u for u in judge.seen) and judge.seen
    assert again.failed == 0  # set-aside comparisons are not counted as failures


def test_cli_resume_after_a_rename(tmp_path, capsys):
    folder = tmp_path / "docs"
    folder.mkdir()
    for i in range(5):
        (folder / ("d%d.md" % i)).write_text("doc %d" % i)
    state = str(tmp_path / "b.db")
    args = ["rank", str(folder), "--rubric", "x", "--judge", "mock", "--state", state, "--json"]
    assert main(args + ["--max-calls", "3"]) == 0
    capsys.readouterr()
    (folder / "d2.md").rename(folder / "e2.md")
    assert main(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert "d2.md" in out["run"]["status_message"]
    assert "d2.md" not in {r["item_id"] for r in out["results"]["ranking"]["leaderboard"]}
