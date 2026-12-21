"""Global offline test guards and isolated universe cache directory."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any

import pytest

from bist_hurst_regime.universe.loader import UNIVERSE_DIR_ENV


@pytest.fixture(autouse=True)
def _isolate_universe_and_block_urlopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """Isolate the local universe cache per test and block unexpected urllib network calls."""
    monkeypatch.setenv(UNIVERSE_DIR_ENV, str(tmp_path / "universe_cache"))

    if request.node.get_closest_marker("network") is not None:
        return

    def _blocked_urlopen(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            f"Unexpected network call via urllib.request.urlopen({args!r}, {kwargs!r}) in offline test"
        )

    monkeypatch.setattr(urllib.request, "urlopen", _blocked_urlopen)
