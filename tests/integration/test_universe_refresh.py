"""Offline integration tests for automatic universe refresh in RegimeScanner."""

from __future__ import annotations

import hashlib
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bist_hurst_regime.data.calendar import BIST_TZ, normalize_datetime_index
from bist_hurst_regime.data.fetch_control import checkpoint
from bist_hurst_regime.data.provider import Bars
from bist_hurst_regime.scanner import RegimeScanner, ScanCancelledError, ScanConfig
from bist_hurst_regime.scanner import scan as scan_module
from bist_hurst_regime.synthetic import generate_gbm_returns, returns_to_prices
from bist_hurst_regime.universe.loader import read_packaged_table
from bist_hurst_regime.universe.updater import IndexDiff, UniverseDiff, UpdateResult


def _make_bars_for_symbol(symbol: str, interval: str = "1d", n_bars: int = 300) -> Bars:
    seed = int.from_bytes(hashlib.sha256(symbol.encode()).digest()[:4], "big")
    rets = generate_gbm_returns(n_bars - 1, mu=0.0004, sigma=0.015, seed=seed)
    closes = returns_to_prices(rets, s0=100.0)
    dates = pd.bdate_range("2024-01-02", periods=n_bars)
    df = normalize_datetime_index(
        pd.DataFrame(
            {
                "Open": closes * 0.999,
                "High": closes * 1.01,
                "Low": closes * 0.99,
                "Close": closes,
                "Volume": np.full(n_bars, 500_000.0),
            },
            index=dates,
        )
    )
    return Bars(symbol=symbol, interval=interval, df=df)


class _FakeYahooProvider:
    """Fast offline replacement for YahooDataProvider in integration tests."""

    def fetch_batch(
        self,
        symbols: list[str],
        *,
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
    ) -> dict[str, Bars]:
        return {sym: _make_bars_for_symbol(sym, interval=interval) for sym in symbols}


def _fast_cfg(**overrides: object) -> ScanConfig:
    base: dict[str, object] = {
        "index": "XU030",
        "sector": "XBANK",
        "timeframes": ("D",),
        "null_mode": "gaussian",
        "n_boot": 19,
        "use_cache": False,
        "save_history": False,
    }
    base.update(overrides)
    return ScanConfig(**base)  # type: ignore[arg-type]


def test_default_provider_refreshes_universe_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scan_module, "YahooDataProvider", _FakeYahooProvider)
    table = read_packaged_table()
    diff = UniverseDiff(
        indices={
            "XU100": IndexDiff(added=("NEW1", "NEW2"), removed=("OLD1", "OLD2")),
            "XU050": IndexDiff(added=(), removed=()),
            "XU030": IndexDiff(added=(), removed=()),
        },
        sector_changes=(),
        name_changes=(),
        period_change=None,
    )
    calls: list[date | None] = []

    def _fake_refresh(*, today: date | None = None) -> UpdateResult:
        calls.append(today)
        checkpoint("downloading")
        return UpdateResult(status="updated", table=table, diff=diff)

    monkeypatch.setattr(scan_module, "auto_refresh_universe", _fake_refresh)

    phases: list[str] = []

    def _progress(done: int, total: int, phase: str) -> None:
        phases.append(phase)

    scanner = RegimeScanner()
    result = scanner.run(_fast_cfg(), progress_cb=_progress)

    assert len(calls) == 1
    assert "universe:refresh" in phases
    assert len(result.signals) > 0
    assert any(
        w.startswith("universe_updated: XU100 +2/-2") and str(table.meta["as_of"]) in w
        for w in result.warnings
    )


def test_custom_provider_never_refreshes(monkeypatch: pytest.MonkeyPatch) -> None:
    called = False

    def _fail_refresh(*, today: date | None = None) -> UpdateResult:
        nonlocal called
        called = True
        raise AssertionError("auto_refresh_universe should not be called")

    monkeypatch.setattr(scan_module, "auto_refresh_universe", _fail_refresh)

    scanner = RegimeScanner(provider=_FakeYahooProvider())
    result = scanner.run(_fast_cfg())
    assert not called
    assert len(result.signals) > 0


def test_custom_symbols_never_refreshes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scan_module, "YahooDataProvider", _FakeYahooProvider)
    called = False

    def _fail_refresh(*, today: date | None = None) -> UpdateResult:
        nonlocal called
        called = True
        raise AssertionError("auto_refresh_universe should not be called")

    monkeypatch.setattr(scan_module, "auto_refresh_universe", _fail_refresh)

    scanner = RegimeScanner()
    result = scanner.run(_fast_cfg(symbols=("THYAO", "GARAN"), sector=None))
    assert not called
    assert len(result.signals) == 2


def test_universe_file_never_refreshes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(scan_module, "YahooDataProvider", _FakeYahooProvider)
    uni_file = tmp_path / "custom.txt"
    uni_file.write_text("THYAO\nGARAN\n", encoding="utf-8")

    called = False

    def _fail_refresh(*, today: date | None = None) -> UpdateResult:
        nonlocal called
        called = True
        raise AssertionError("auto_refresh_universe should not be called")

    monkeypatch.setattr(scan_module, "auto_refresh_universe", _fail_refresh)

    scanner = RegimeScanner()
    result = scanner.run(_fast_cfg(index=str(uni_file), sector=None))
    assert not called
    assert len(result.signals) == 2


def test_injected_now_never_refreshes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scan_module, "YahooDataProvider", _FakeYahooProvider)
    called = False

    def _fail_refresh(*, today: date | None = None) -> UpdateResult:
        nonlocal called
        called = True
        raise AssertionError("auto_refresh_universe should not be called")

    monkeypatch.setattr(scan_module, "auto_refresh_universe", _fail_refresh)

    scanner = RegimeScanner()
    ref_now = datetime(2026, 12, 22, 19, 0, tzinfo=BIST_TZ)
    result = scanner.run(_fast_cfg(), now=ref_now)
    assert not called
    assert len(result.signals) > 0


def test_disabled_flag_never_refreshes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scan_module, "YahooDataProvider", _FakeYahooProvider)
    called = False

    def _fail_refresh(*, today: date | None = None) -> UpdateResult:
        nonlocal called
        called = True
        raise AssertionError("auto_refresh_universe should not be called")

    monkeypatch.setattr(scan_module, "auto_refresh_universe", _fail_refresh)

    scanner = RegimeScanner()
    result = scanner.run(_fast_cfg(auto_update_universe=False))
    assert not called
    assert len(result.signals) > 0


def test_refresh_failure_adds_warning_and_scan_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(scan_module, "YahooDataProvider", _FakeYahooProvider)
    table = read_packaged_table()
    expected_as_of = str(table.meta["as_of"])

    def _fake_failed_refresh(*, today: date | None = None) -> UpdateResult:
        return UpdateResult(status="failed", table=table, error="connection refused")

    monkeypatch.setattr(scan_module, "auto_refresh_universe", _fake_failed_refresh)

    scanner = RegimeScanner()
    result = scanner.run(_fast_cfg())
    assert len(result.signals) > 0
    assert any(
        w == f"universe_refresh_failed: using list as_of={expected_as_of}"
        for w in result.warnings
    )


def test_refresh_cancellation_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scan_module, "YahooDataProvider", _FakeYahooProvider)
    table = read_packaged_table()

    def _fake_refresh_with_checkpoint(*, today: date | None = None) -> UpdateResult:
        checkpoint("downloading")
        return UpdateResult(status="fresh", table=table)

    monkeypatch.setattr(scan_module, "auto_refresh_universe", _fake_refresh_with_checkpoint)

    def _cancel_on_refresh(done: int, total: int, phase: str) -> None:
        if phase == "universe:refresh":
            raise ScanCancelledError("cancelled during universe refresh")

    scanner = RegimeScanner()
    with pytest.raises(ScanCancelledError, match="cancelled during universe refresh"):
        scanner.run(_fast_cfg(), progress_cb=_cancel_on_refresh)


def test_analyze_ticker_never_refreshes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scan_module, "YahooDataProvider", _FakeYahooProvider)
    called = False

    def _fail_refresh(*, today: date | None = None) -> UpdateResult:
        nonlocal called
        called = True
        raise AssertionError("auto_refresh_universe should not be called")

    monkeypatch.setattr(scan_module, "auto_refresh_universe", _fail_refresh)

    scanner = RegimeScanner()
    profile = scanner.analyze_ticker("THYAO", timeframes=("D",), config=_fast_cfg(sector=None))
    assert not called
    assert profile.symbol == "THYAO"
    assert len(profile.signals) == 1
