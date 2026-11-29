"""Place a model's answers among reference answers with the pairwise_rank scorer. Free and offline:

    uv venv && uv pip install 'supposing[inspect]'
    .venv/bin/inspect eval pairwise_task.py --model mockllm/model

mockllm answers every question with the same fixed text, and the mock judge prefers the text with the higher
hidden [[q=...]] score (a text without one gets a fixed score from its hash). Use a real model and
judge="quick" (with OPENROUTER_API_KEY), or model_role="grader" with --model-role grader=<model>, for real
results.
"""
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.solver import generate

from supposing.inspect import pairwise_rank

RUBRIC = "Which answer explains the idea more clearly and correctly to a new programmer?"


@task
def pairwise_answers():
    return Task(
        dataset=[
            Sample(input="What does a hash map do?",
                   target=["It stores values under keys and finds them fast. [[q=0.8]]",
                           "It is a kind of list. [[q=0.2]]"]),
            Sample(input="Why write tests?",
                   target=["So you learn quickly when a change breaks something. [[q=0.9]]",
                           "Because the manager asks for them. [[q=0.1]]",
                           "To make the code longer. [[q=0.05]]"]),
        ],
        solver=generate(),
        scorer=pairwise_rank(RUBRIC, judge="mock"),
    )
