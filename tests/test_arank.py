"""sp-m1d.51: rank() works inside a running event loop (Jupyter, async apps); arank() can be awaited."""
import asyncio
import warnings

from supposing import arank, rank

DOCS = {"a": "alpha [[q=0.9]]", "b": "beta [[q=0.5]]", "c": "gamma [[q=0.1]]", "d": "delta [[q=0.3]]"}


def test_rank_inside_a_running_loop_returns_a_ranking():
    async def notebook_cell():
        return rank(DOCS, "x", judge="mock", seed=3)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # no "coroutine was never awaited"
        ranking = asyncio.run(notebook_cell())
    assert [r["item_id"] for r in ranking.leaderboard] == [r["item_id"] for r in rank(DOCS, "x", judge="mock", seed=3).leaderboard]


def test_arank_gives_the_same_leaderboard_and_reports_progress():
    seen = []
    ranking = asyncio.run(arank(DOCS, "x", judge="mock", seed=3, on_progress=lambda d, t: seen.append((d, t))))
    assert ranking.leaderboard == rank(DOCS, "x", judge="mock", seed=3).leaderboard
    assert seen and seen[-1][0] == len([c for c in ranking.comparisons if c.status == "done"])
