"""Any OpenAI-compatible chat completions API: OpenRouter, Ollama, vLLM, LM Studio, OpenAI itself."""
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

OPENROUTER_URL = "https://openrouter.ai/api/v1"
CONNECT_TIMEOUT = 5.0  # seconds to open a connection before giving up on the endpoint


def error_message(response: httpx.Response) -> str:
    """The API's own error message, without the rest of the body (OpenRouter adds the account's user_id)."""
    try:
        data = response.json()
    except ValueError:
        data = None
    err = data.get("error") if isinstance(data, dict) else None
    if isinstance(err, dict) and err.get("message"):
        return str(err["message"])[:300]
    if isinstance(err, str) and err:
        return err[:300]
    return response.text[:300]


class OpenAICompatProvider:
    name = "openai_compat"

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str = OPENROUTER_URL,
        temperature: float | None = None,
        max_tokens: int = 2000,
        extra_body: dict[str, Any] | None = None,
        max_attempts: int = 4,
        headers: dict[str, str] | None = None,
    ):
        if not model:
            raise ProviderError("Choose a model.", fatal=True)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_body = extra_body or {}
        self.max_attempts = max_attempts
        all_headers = {"X-Title": "Supposing", **(headers or {})}
        if api_key:
            all_headers["Authorization"] = "Bearer " + api_key
        self.base_url = base_url
        # Only OpenRouter puts the call's price in the reply (usage.cost); other endpoints report tokens only.
        self.reports_cost = "openrouter.ai" in base_url
        self._pace = Pace()
        self._client = httpx.AsyncClient(
            base_url=base_url, headers=all_headers, timeout=httpx.Timeout(300, connect=CONNECT_TIMEOUT)
        )

    async def complete(self, system: str, user: str, images: Any = None, max_tokens: int | None = None) -> Completion:
        """One reply. ``max_tokens`` caps this reply instead of the provider's own cap; a provider set to reason
        (``reasoning`` in OpenRouter's body) keeps at least its own cap, because thinking counts toward it."""
        content: Any = user
        blocks = image_blocks(images)
        if blocks:
            content = []
            for i, (media_type, data) in enumerate(blocks):
                caption = image_caption(i, len(blocks))
                if caption:
                    content.append({"type": "text", "text": caption})
                content.append({"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % (media_type, data)}})
            content.append({"type": "text", "text": user})
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "max_tokens": self._cap(max_tokens),
            **self.extra_body,
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        last_error = "unknown error"
        for attempt in range(self.max_attempts):
            await self._pace.wait()
            started = time.monotonic()
            wait: float | None = None
            try:
                response = await self._client.post("/chat/completions", json=body)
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
                    last_error = "HTTP %s: %s" % (response.status_code, error_message(response))
                    refused = status_error(response.status_code, error_message(response))
                    if refused:
                        raise refused
                    if response.status_code == 429:
                        wait = await self._pace.slow_down(retry_after(response))
            if attempt + 1 < self.max_attempts and wait is None:
                await asyncio.sleep(backoff(attempt))
        raise ProviderError(last_error)

    def _cap(self, max_tokens: int | None) -> int:
        if max_tokens is None:
            return self.max_tokens
        return max(int(max_tokens), self.max_tokens) if "reasoning" in self.extra_body else int(max_tokens)

    @staticmethod
    def _read(response: httpx.Response, started: float) -> Completion | str:
        """A 200 reply as a Completion, or why it could not be read (a gateway's HTML page, an error object, no
        choices): worth retrying."""
        try:
            data = response.json()
        except ValueError:
            return "the endpoint answered 200 with a body that is not JSON: %r" % response.text[:300]
        if not isinstance(data, dict):
            return "the endpoint answered 200 with unexpected JSON: %r" % response.text[:300]
        err = data.get("error")
        if err:
            return str(err.get("message", err) if isinstance(err, dict) else err)[:300]
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return "the endpoint answered 200 with no choices: %r" % response.text[:300]
        choice = choices[0]
        if choice.get("error"):  # OpenRouter: a provider error mid-generation
            e = choice["error"]
            return str(e.get("message", e) if isinstance(e, dict) else e)[:300]
        message: dict[str, Any] = choice["message"] if isinstance(choice.get("message"), dict) else {}
        usage: dict[str, Any] = data["usage"] if isinstance(data.get("usage"), dict) else {}
        # An empty reply is returned, not retried here: the model was paid for it, and the caller decides whether
        # to try again (judge_pair tries once more, unless the reply was cut off at max_tokens).
        return Completion(
            text=str(message.get("content") or "").strip(),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            cost_usd=usage.get("cost"),
            latency_ms=int((time.monotonic() - started) * 1000),
            cut_off=choice.get("finish_reason") == "length",
        )

    async def close(self) -> None:
        await self._client.aclose()


def openrouter(
    model: str,
    api_key: str,
    zero_data_retention: bool = False,
    max_price: dict[str, float] | None = None,
    quantizations: list[str] | None = None,
    reasoning: dict[str, Any] | None = None,
    **kwargs: Any,
) -> OpenAICompatProvider:
    """OpenRouter, with usage accounting on and, optionally: routing only to providers that keep no data; only to
    providers at or under ``max_price`` (USD per million tokens, ``{"prompt": ..., "completion": ...}``) and of the
    given ``quantizations``; and a ``reasoning`` setting such as ``{"effort": "low"}``
    (https://openrouter.ai/docs/guides/routing/provider-selection)."""
    extra: dict[str, Any] = {"usage": {"include": True}}
    routing: dict[str, Any] = {}
    if zero_data_retention:
        routing.update({"data_collection": "deny", "zdr": True})
    if max_price:
        routing["max_price"] = dict(max_price)
    if quantizations:
        routing["quantizations"] = list(quantizations)
    if routing:
        extra["provider"] = routing
    if reasoning:
        extra["reasoning"] = dict(reasoning)
    if not api_key:
        raise ProviderError("No OpenRouter key.", fatal=True)
    provider = OpenAICompatProvider(model, api_key=api_key, base_url=OPENROUTER_URL, extra_body=extra, **kwargs)
    provider.name = "openrouter"
    return provider
