"""The judge, in the words the web app, the API, the CLI and the MCP tools share (DESIGN.md 4.13).

A judge is a string: a level (``quick``, the default, ``economy``, ``balanced`` or ``thorough``), an OpenRouter model id
(it contains a ``/``), ``mock`` (free, made-up verdicts) or ``claude_cli`` (your Claude subscription, on your
own machine only). The levels name the same models as the API's ``LEVEL_MODELS``.

The hosted API runs a level, one model each, never a model picked by id (owner, 2026-12-07): ``hosted=True`` refuses
any other OpenRouter model, which runs on your own machine with your own OpenRouter key (``supposing rank``).
"""
from __future__ import annotations

import difflib
from typing import Any

from ..errors import SupposingError

LEVELS: dict[str, str] = {
    "economy": "mistralai/mistral-nemo",
    "quick": "anthropic/claude-haiku-5.5",
    "balanced": "anthropic/claude-sonnet-5.5",
    "thorough": "anthropic/claude-opus-5.5",
}
DEFAULT_JUDGE = "quick"
PROVIDER_JUDGES = ("mock", "claude_cli")  # provider names that are judges on their own, in the API too
LOCAL_PROVIDERS = ("anthropic", "openai_compat")  # judges only `supposing rank` can use
PROVIDER_DEFAULT_MODEL = {"mock": "mock", "claude_cli": "haiku"}

JUDGE_HELP = ("a level: quick (the default), economy, balanced or thorough, one model each. On your own machine also "
              "any OpenRouter model id such as anthropic/claude-opus-5.5 (your OPENROUTER_API_KEY), mock (free, "
              "made-up verdicts, for trying things) and claude_cli (your Claude subscription).")
HOSTED_ONLY_LEVELS = ("The hosted API runs a level, not a model: economy, quick, balanced or thorough. Any other "
                      "OpenRouter model runs on your own machine with your own OPENROUTER_API_KEY: supposing rank ... "
                      "--judge %s.")


class JudgeError(SupposingError, ValueError):
    """A judge value no surface accepts. The message says which values work."""

    code = "invalid_judge"


def parse_judge(value: str | None, model: str | None = None, local: bool = False,
                hosted: bool = False) -> dict[str, Any]:
    """``{provider, model, level}`` for a judge string. ``model`` picks the model of a provider judge
    (``claude_cli``, and locally ``anthropic`` or ``openai_compat``); ``local`` allows the local-only providers.
    ``hosted`` is for the Supposing API: an OpenRouter judge must be a level (or a level's own model id)."""
    v = (value or DEFAULT_JUDGE).strip()
    providers = PROVIDER_JUDGES + (LOCAL_PROVIDERS if local else ())
    if v in providers:
        chosen = model or PROVIDER_DEFAULT_MODEL.get(v)
        if not chosen:
            example = {"anthropic": "claude-haiku-5-5 (an Anthropic model id)",
                       "openai_compat": "llama3.2 (the name your server uses)"}.get(v, "<name>")
            raise JudgeError("The %s judge needs a model: add --model, e.g. --model %s." % (v, example))
        return {"provider": v, "model": chosen, "level": None}
    if model:
        if hosted:
            raise JudgeError("--model goes with a provider judge (%s). In the cloud, pick a level: --judge economy, "
                             "quick, balanced or thorough." % ", ".join(providers))
        raise JudgeError("--model goes with a provider judge (%s). For OpenRouter, pass the model as the judge: "
                         "--judge %s." % (", ".join(providers), model if "/" in model else "anthropic/claude-opus-5.5"))
    if v in LEVELS:
        return {"provider": "openrouter", "model": LEVELS[v], "level": v}
    if "/" in v:
        level = next((k for k, m in LEVELS.items() if m == v), None)
        if hosted and level is None:
            raise JudgeError(HOSTED_ONLY_LEVELS % v)
        return {"provider": "openrouter", "model": v, "level": level}
    if v in LOCAL_PROVIDERS:
        raise JudgeError("The %s judge works only on this machine: use supposing rank." % v)
    near = difflib.get_close_matches(v, [*LEVELS, *PROVIDER_JUDGES, *LOCAL_PROVIDERS], n=1, cutoff=0.6)
    if near:
        raise JudgeError("Unknown judge %r. Did you mean %s?" % (v, near[0]))
    if hosted:
        raise JudgeError("Unknown judge %r. Use a level: quick, economy, balanced or thorough." % v)
    raise JudgeError("Unknown judge %r. Use quick, economy, balanced, thorough, an OpenRouter model id like "
                     "anthropic/claude-haiku-5.5, mock or claude_cli." % v)


def api_judge(value: str | None, model: str | None = None) -> str | dict[str, str] | None:
    """What a run request to the hosted API sends as ``judge``: a level, a provider judge's name, or
    ``{provider, model}`` for a provider judge with its own model. A level's model id is sent as its level; any other
    OpenRouter model raises :class:`JudgeError`. None leaves the API's default (quick)."""
    if value is None and model is None:
        return None
    j = parse_judge(value, model, hosted=True)
    if model:
        return {"provider": j["provider"], "model": j["model"]}
    return j["level"] or (value or DEFAULT_JUDGE).strip()
