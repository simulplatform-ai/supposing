"""An Inspect scorer that places each output among reference answers, in pairs, with Supposing.

Inspect scores one sample at a time, so this scorer ranks the model's output together with the sample's
target texts (one or more reference answers) against your rubric, comparing two at a time. The score is the
share of references the output is ranked above: 1.0 when it ranks first, 0.0 when it ranks last. The
explanation gives the ranking with each text's range of places, and the metadata its place and range.

    from supposing_scorer import pairwise_rank

    Task(dataset=..., solver=generate(), scorer=pairwise_rank("Which answer is clearer and more correct?"))

The judge is a Supposing judge (``judge="mock"`` is free and offline; ``"quick"`` or an OpenRouter model id
for a real one) or, with ``model_role="grader"``, the Inspect model bound to that role
(``--model-role grader=openai/...``), so the judge's calls go through Inspect's own model config and logs.
Copy this file next to your task; it needs ``uv pip install supposing`` (or ``pip install supposing``).
"""
from __future__ import annotations

from typing import Any

import anyio
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, Model, get_model
from inspect_ai.scorer import Score, Target, mean, scorer, stderr
from inspect_ai.solver import TaskState

from supposing import Completion, Item, RankConfig, rank, run_ranking


class InspectJudge:
    """A Supposing judge that calls an Inspect model."""

    name = "inspect"

    def __init__(self, model: Model):
        self._model = model
        self.model = str(model)

    async def complete(self, system: str, user: str) -> Completion:
        out = await self._model.generate([ChatMessageSystem(content=system), ChatMessageUser(content=user)])
        return Completion(text=out.completion)

    async def close(self) -> None:
        pass


@scorer(metrics=[mean(), stderr()])
def pairwise_rank(rubric: str, judge: str = "quick", model_role: str | None = None, **settings: Any):
    """Score the output by its place among the target texts. ``settings`` are RankConfig fields (``rounds``,
    ``both_orders``, ``max_calls``, ``max_cost_usd``, ``seed``)."""

    async def score(state: TaskState, target: Target) -> Score:
        references = [t for t in target.target if t.strip()]
        if not references:
            raise ValueError("pairwise_rank needs at least one reference answer in the sample's target.")
        docs = {"output": state.output.completion}
        docs.update({"reference %d" % (i + 1): text for i, text in enumerate(references)})
        if model_role:
            items = [Item(id=k, text=v) for k, v in docs.items()]
            provider = InspectJudge(get_model(role=model_role, required=True))
            ranking = await run_ranking(items, rubric, provider, RankConfig.from_dict(settings))
        else:
            ranking = await anyio.to_thread.run_sync(lambda: rank(docs, rubric, judge=judge, **settings))
        row = next(r for r in ranking.leaderboard if r["item_id"] == "output")
        lines = ["%d. %s (could be %d-%d)" % (r["rank"], r["item_id"], r["rank_lo"], r["rank_hi"])
                 for r in ranking.leaderboard]
        return Score(
            value=(len(docs) - row["rank"]) / (len(docs) - 1),
            answer=state.output.completion,
            explanation="%s (%d judge calls)\n%s" % (ranking.summary, len(ranking.comparisons), "\n".join(lines)),
            metadata={"rank": row["rank"], "rank_lo": row["rank_lo"], "rank_hi": row["rank_hi"],
                      "judge_calls": len(ranking.comparisons), "cost_usd": ranking.cost_usd},
        )

    return score
