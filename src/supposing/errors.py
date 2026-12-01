"""The one exception base every error from the library derives from."""
from __future__ import annotations


class SupposingError(Exception):
    """Any error the library raises on purpose. ``code`` is a stable name for the cause, safe to branch on;
    ``hint`` says what to do next, when there is something to say. Subclasses: ``RunError``, ``ConfigError``,
    ``ProviderError``, ``JudgeError``, ``RecordsError`` and the cloud client's ``CloudError``."""

    code: str = "error"

    def __init__(self, message: str = "", *, code: str | None = None, hint: str | None = None):
        super().__init__(message)
        if code is not None:
            self.code = code
        self.hint = hint
