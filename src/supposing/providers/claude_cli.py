"""The local ``claude`` CLI in headless mode, which uses a Claude subscription login. For local use only."""
from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import tempfile
import time
from typing import Any

from .base import Completion, ProviderError, image_blocks, image_caption


class ClaudeCLIProvider:
    """Runs ``claude -p`` once per call, with no tools, from an empty directory so no project context leaks in."""

    name = "claude_cli"
    reports_cost = False  # a subscription: no price per call, so a spend cap cannot hold

    def __init__(self, model: str = "haiku", binary: str | None = None, timeout: float = 600):
        found = binary or shutil.which("claude")
        if not found:
            raise ProviderError("The `claude` CLI was not found on PATH.", fatal=True)
        self.timeout = timeout
        self.binary: str = found
        self.model = model
        self._cwd = tempfile.mkdtemp(prefix="supposing-claude-")

    def args(self, system: str, images: bool = False) -> list[str]:
        args = [
            self.binary, "-p",
            "--model", self.model,
            "--output-format", "json",
            "--system-prompt", system,
            "--tools", "",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--no-session-persistence",
        ]
        if images:
            # Images need a structured message, which only the stream-json input format takes; stream-json input
            # requires stream-json output, which requires --verbose.
            args[args.index("--output-format") + 1] = "stream-json"
            args += ["--input-format", "stream-json", "--verbose"]
        return args

    @staticmethod
    def stdin_payload(user: str, images: Any = None) -> bytes:
        """The prompt as plain text or, with images, as one stream-json user message with the images first."""
        blocks = image_blocks(images)
        if not blocks:
            return user.encode()
        content: list[dict[str, Any]] = []
        for i, (media_type, data) in enumerate(blocks):
            caption = image_caption(i, len(blocks))
            if caption:
                content.append({"type": "text", "text": caption})
            content.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}})
        content.append({"type": "text", "text": user})
        return (json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n").encode()

    @staticmethod
    def read_output(out: str, streamed: bool) -> dict[str, Any]:
        """The result object: the whole output in json mode, the last ``result`` event in stream-json mode."""
        if not streamed:
            try:
                data = json.loads(out or "{}")
            except json.JSONDecodeError:
                return {}
            return data if isinstance(data, dict) else {}
        result: dict[str, Any] = {}
        for line in out.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and event.get("type") == "result":
                result = event
        return result

    async def complete(self, system: str, user: str, images: Any = None, max_tokens: int | None = None) -> Completion:
        """One reply. ``max_tokens`` is accepted and not applied: the CLI has no per-reply cap, and a subscription
        is not billed per token."""
        streamed = bool(image_blocks(images))
        args = self.args(system, streamed)
        payload = self.stdin_payload(user, images)
        last_error = "unknown error"
        for attempt in range(3):
            started = time.monotonic()
            proc = await asyncio.create_subprocess_exec(
                *args,
                cwd=self._cwd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                out, err = await asyncio.wait_for(proc.communicate(payload), timeout=self.timeout)
            except asyncio.TimeoutError:  # the builtin TimeoutError only from Python 3.11
                await _stop(proc)
                last_error = "claude CLI timed out after %d s" % self.timeout
                continue
            except asyncio.CancelledError:
                await _stop(proc)
                raise
            data = self.read_output(out.decode(), streamed)
            if proc.returncode == 0 and data.get("result") and not data.get("is_error"):
                usage = data.get("usage") or {}
                prompt_tokens = sum(
                    usage.get(k) or 0
                    for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
                )
                return Completion(
                    text=str(data["result"]).strip(),
                    prompt_tokens=prompt_tokens or None,
                    completion_tokens=usage.get("output_tokens"),
                    cost_usd=None,  # a subscription is not billed per call
                    latency_ms=int((time.monotonic() - started) * 1000),
                )
            last_error = (str(data.get("result") or "") or err.decode() or out.decode() or "claude CLI failed")[:400]
            if "unrecognized_model" in err.decode() + out.decode() or "issue with the selected model" in last_error:
                raise ProviderError("The claude CLI does not know the model %r. Use haiku, sonnet or opus, or a full "
                                    "Claude model id." % self.model, fatal=True)
            await asyncio.sleep(3 * (attempt + 1))
        raise ProviderError(last_error)

    async def close(self) -> None:
        shutil.rmtree(self._cwd, ignore_errors=True)


async def _stop(proc: asyncio.subprocess.Process) -> None:
    """Kill a claude process and reap it, so no zombie is left."""
    with contextlib.suppress(ProcessLookupError):
        proc.kill()
    with contextlib.suppress(Exception):
        await asyncio.wait_for(proc.wait(), timeout=5)
