"""Cooperative fetch liveness checkpoints and interruptible sleep via ContextVar."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_HOOK: ContextVar[Callable[[str], None] | None] = ContextVar("bhr_fetch_hook", default=None)


@contextmanager
def fetch_hook(hook: Callable[[str], None] | None) -> Iterator[None]:
    """Bind a per-context liveness/cancellation hook for the duration of a fetch."""
    token = _HOOK.set(hook)
    try:
        yield
    finally:
        _HOOK.reset(token)


def checkpoint(detail: str = "") -> None:
    """Report liveness; the active hook may raise to cancel the fetch."""
    hook = _HOOK.get()
    if hook is not None:
        hook(detail)


def interruptible_sleep(seconds: float, poll: float = 0.25) -> None:
    """Sleep for up to ``seconds`` while polling ``checkpoint()`` every ``poll`` seconds."""
    checkpoint()
    if seconds <= 0.0:
        return
    step = poll if poll > 0.0 else 0.05
    deadline = time.monotonic() + seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            break
        time.sleep(min(step, remaining))
        checkpoint()
