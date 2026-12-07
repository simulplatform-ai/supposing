"""What every model provider implements: given a system and a user prompt, return text."""
from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass
from typing import Any, Protocol

from ..errors import SupposingError

MAX_RETRY_AFTER = 60.0  # seconds: the longest wait a rate limit's Retry-After is honoured for


class ProviderError(SupposingError):
    """A call failed. Two questions, answered separately:

    - ``retryable``: whether trying this call again could help (a rate limit, a timeout, a server fault). False for
      a refusal of this request: input too long for the model's context, a moderation flag, a malformed request.
    - ``fatal``: whether the run cannot go on at all (a missing or refused key, no credit, an unknown model, a
      local server that is not running). A fatal error is never retryable.

    A refusal that is neither costs that one comparison: it is recorded as failed and the run continues.
    ``spent`` holds what the calls made before the failure cost (judge_pair sets it), so it is still recorded.
    """

    code = "provider_error"

    def __init__(self, message: str, retryable: bool = True, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal
        self.retryable = retryable and not fatal
        self.spent: Completion | None = None
        self.calls = 0  # model calls this failure covers, the failed one included (set by judge_pair)


def is_local(base_url: str) -> bool:
    """Whether a base URL points at this machine or a private network (where a refused connection means the
    server is not running, not a passing network fault)."""
    import ipaddress
    from urllib.parse import urlparse

    host = urlparse(base_url).hostname or ""
    if host in ("localhost",) or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local


# HTTP statuses that refuse every call of a run, and those that refuse only this request.
FATAL_STATUS = (401, 402, 404)
REFUSED_STATUS = (400, 403, 413, 422)


def status_error(status: int, message: str) -> ProviderError | None:
    """The ProviderError for a non-200 status that retrying cannot fix, or None for one worth retrying."""
    text = "HTTP %s: %s" % (status, message)
    if status in FATAL_STATUS:
        return ProviderError(text, fatal=True)
    if status in REFUSED_STATUS:
        return ProviderError(text, retryable=False)
    return None


def backoff(attempt: int) -> float:
    """Seconds to wait before retry ``attempt + 1`` of a failed request: 1.5, 3, 6, ... plus jitter."""
    return 1.5 * (2**attempt) + random.random()


def retry_after(response: Any) -> float | None:
    """How long a rate-limited reply asks us to wait, in seconds, capped at ``MAX_RETRY_AFTER``: ``Retry-After``
    (seconds), else ``retry-after-ms``, else Anthropic's or OpenAI's reset headers when they hold seconds."""
    headers = getattr(response, "headers", {}) or {}
    for name, scale in (("retry-after", 1.0), ("retry-after-ms", 0.001), ("x-ratelimit-reset-requests", 1.0),
                        ("anthropic-ratelimit-requests-reset", None)):
        raw = headers.get(name)
        if not raw:
            continue
        if scale is None:  # an RFC 3339 time
            from datetime import datetime, timezone

            try:
                when = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            except ValueError:
                continue
            seconds = (when - datetime.now(timezone.utc)).total_seconds()
        else:
            try:
                seconds = float(str(raw).rstrip("s")) * scale
            except ValueError:
                continue
        return max(0.0, min(MAX_RETRY_AFTER, seconds))
    return None


class Pace:
    """A pause shared by every call of one provider: when one call is told to wait (HTTP 429 with Retry-After),
    the others wait too instead of each rediscovering the limit."""

    def __init__(self) -> None:
        self.resume_at = 0.0

    async def wait(self) -> None:
        delay = self.resume_at - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)

    async def slow_down(self, seconds: float | None) -> float | None:
        """Pause every call for ``seconds`` (None: the caller backs off as usual). Returns the pause."""
        if seconds is None:
            return None
        self.resume_at = max(self.resume_at, time.monotonic() + seconds)
        return seconds


def unreachable(base_url: str, exc: Exception) -> str:
    """One actionable line for an endpoint that cannot be reached."""
    local = is_local(base_url)
    hint = (" Is the server running (for Ollama: `ollama serve`)? Check the base URL." if local else
            " Check the base URL and your network.")
    return "Could not connect to %s (%s).%s" % (base_url, type(exc).__name__, hint)


def image_blocks(images: Any) -> list[tuple[str, str]]:
    """``(media_type, base64 data)`` for each image a call carries: image objects or dicts with
    ``media_type`` and ``data``."""
    out = []
    for im in images or ():
        media_type = im.get("media_type") if isinstance(im, dict) else getattr(im, "media_type", None)
        data = im.get("data") if isinstance(im, dict) else getattr(im, "data", None)
        if not media_type or not data:
            raise ProviderError("An image needs a media_type and base64 data.", retryable=False)
        out.append((str(media_type), str(data)))
    return out


def image_caption(index: int, total: int) -> str | None:
    """With several images, each is introduced so the model knows their order."""
    return "Image %d of %d:" % (index + 1, total) if total > 1 else None


@dataclass
class Completion:
    """A model's reply, with usage when the provider reports it. ``cost_usd`` is None when unknown. ``cut_off`` is
    True when the model stopped at its output limit (``finish_reason`` "length", ``stop_reason`` "max_tokens")."""

    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None
    latency_ms: int | None = None
    cut_off: bool = False


# The built-in providers' complete() also takes images=[...] (each with media_type and base64 data, shown before
# the user message) and max_tokens=; the hosted simulation engine passes them for image material.
class Provider(Protocol):
    """A judge model. Implement ``complete`` (and ``close``, for cleanup) to plug in any model. Both may be
    plain functions or ``async``; a plain ``complete`` runs in a worker thread.

    ``complete`` should retry transient failures itself and raise ``ProviderError`` when it gives up: with
    ``retryable=False`` when this request was refused and trying it again cannot help, and ``fatal=True`` when no
    call of the run can succeed (bad key, no credit, unknown model).
    """

    name: str
    model: str
    # Optional: False when replies never carry a price (Completion.cost_usd), so max_cost_usd cannot be enforced
    # and is refused before any call. Leave it out to have the first reply decide.

    async def complete(self, system: str, user: str) -> Completion: ...

    async def close(self) -> None: ...
