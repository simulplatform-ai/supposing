"""Plug in your own judge by implementing the two-method ``Provider`` protocol.

    python examples/custom_judge.py

Anything that turns a system prompt and a user prompt into text can judge: a model behind your own gateway,
a rules engine, or a human in a loop. This one prefers the shorter text, and answers in the JSON shape the
judge prompt asks for.
"""
from __future__ import annotations

import json

from supposing import Completion, rank, read_prompt


class ShorterIsBetter:
    name = "shorter"
    model = "rule"

    async def complete(self, system: str, user: str) -> Completion:
        blocks = read_prompt(user)  # the message's blocks by name: criteria, text_a, text_b, ...
        a, b = blocks["text_a"], blocks["text_b"]
        winner = "A" if len(a) <= len(b) else "B"
        return Completion(text=json.dumps({"reasoning": "Text %s is shorter." % winner, "winner": winner}))

    async def close(self) -> None:
        pass


answers = {
    "terse": "Use a list.",
    "medium": "A list works well here because order matters.",
    "long": "There are several options, but on balance a list is the best fit, because order matters and "
            "the collection is small.",
}
ranking = rank(answers, "Which answer is more concise?", judge=ShorterIsBetter(), rounds=3)
print([row["item_id"] for row in ranking.leaderboard])
assert ranking.leaderboard[0]["item_id"] == "terse"
