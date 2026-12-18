"""Obsidian Desk local web dashboard package for bist-hurst-regime."""

from __future__ import annotations

from typing import Any


def create_app(*args: Any, **kwargs: Any) -> Any:
    """Create the FastAPI application (requires ``bist-hurst-regime[web]``)."""
    try:
        from .app import create_app as _create_app
    except ImportError as exc:
        raise ImportError(
            "FastAPI and uvicorn are required for the web dashboard. "
            "Install with: pip install 'bist-hurst-regime[web]'"
        ) from exc
    return _create_app(*args, **kwargs)


__all__ = ["create_app"]
