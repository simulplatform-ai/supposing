"""The Anthropic Messages API, called directly."""
from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from .base import (
    Completion,
    Pace,
    ProviderError,
    backoff,
    image_blocks,
    image_caption,
    is_local,
    retry_after,
    status_error,
    unreachable,
)
from .openai_compat import error_message

ANTHROPIC_URL = "https://api.anthropic.com"
CONNECT_TIMEOUT = 5.0  # seconds to open a connection before giving up on the endpoint


class AnthropicProvider:
    name = "anthropic"
    reports_cost = False  # the Messages API returns tokens, not a price

    def __init__(self, model: str, api_key: str, max_tokens: int = 2000, temperature: float | None = None,
                 max_attempts: int = 4, base_url: str = ANTHROPIC_URL):
        if not api_key:
            raise ProviderError("No Anthropic API key.", fatal=True)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_attempts = max_attempts
        self.base_url = base_url
        self._pace = Pace()
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
            timeout=httpx.Timeout(300, connect=CONNECT_TIMEOUT),
        )

    async def complete(self, system: str, user: str, images: Any = None, max_tokens: int | None = None) -> Completion:
        """One reply. ``max_tokens`` caps this reply instead of the provider's own cap."""
        content: Any = user
        blocks = image_blocks(images)
        if blocks:
            content = []
            for i, (media_type, data) in enumerate(blocks):
                caption = image_caption(i, len(blocks))
                if caption:
                    content.append({"type": "text", "text": caption})
                content.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}})
            content.append({"type": "text", "text": user})
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens if max_tokens is None else int(max_tokens),
            # The system prompt is identical across a run, so cache it.
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": content}],
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        last_error = "unknown error"
        for attempt in range(self.max_attempts):
            await self._pace.wait()
            started = time.monotonic()
            wait: float | None = None
            try:
                response = await self._client.post("/v1/messages", json=body)
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                # On this machine or a private network nothing is listening, or the address is wrong: retrying
                # cannot help. A public service (OpenRouter, Anthropic) may have had a passing fault: retry.
                if is_local(str(self._client.base_url)):
                    raise ProviderError(unreachable(str(self._client.base_url), exc), fatal=True) from exc
                last_error = unreachable(str(self._client.base_url), exc)
            except httpx.HTTPError as exc:
                last_error = "network error: %r" % exc
            else:
                if response.status_code == 200:
                    reply = self._read(response, started)
                    if isinstance(reply, Completion):
                        return reply
                    last_error = reply
                else:
                    message = error_message(response)
                    last_error = "HTTP %s: %s" % (response.status_code, message)
                    refused = status_error(response.status_code, message)
                    if refused:
                        raise refused
                    if response.status_code in (429, 529):
                        wait = await self._pace.slow_down(retry_after(response))
            if attempt + 1 < self.max_attempts and wait is None:
                await asyncio.sleep(backoff(attempt))
        raise ProviderError(last_error)

    def _read(self, response: httpx.Response, started: float) -> Completion | str:
        """A 200 reply as a Completion, or why it could not be read (worth retrying)."""
        try:
            data = response.json()
        except ValueError:
            return "Anthropic answered 200 with a body that is not JSON: %r" % response.text[:300]
        if not isinstance(data, dict) or not isinstance(data.get("content", []), list):
            return "Anthropic answered 200 with unexpected JSON: %r" % response.text[:300]
        if data.get("type") == "error" or data.get("error"):
            return error_message(response)
        text = "".join(str(b.get("text", "")) for b in data.get("content", [])
                       if isinstance(b, dict) and b.get("type") == "text")
        usage: dict[str, Any] = data["usage"] if isinstance(data.get("usage"), dict) else {}
        prompt_tokens = sum(usage.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens",
                                                         "cache_read_input_tokens"))
        # An empty reply is returned, not retried here: it was paid for (see openai_compat).
        return Completion(
            text=text.strip(),
            prompt_tokens=prompt_tokens or None,
            completion_tokens=usage.get("output_tokens"),
            cost_usd=None,
            latency_ms=int((time.monotonic() - started) * 1000),
            cut_off=data.get("stop_reason") == "max_tokens",
        )

    async def close(self) -> None:
        await self._client.aclose()
