"""Smoke test for package import."""

from bist_hurst_regime import __version__


def test_version() -> None:
    assert __version__ == "0.1.0"
