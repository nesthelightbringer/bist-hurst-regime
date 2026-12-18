"""Offline unit tests for calendar, resampling, DQ gate, cache, CSV provider, and clone guard."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bist_hurst_regime.data.cache import CachedDataProvider, DiskBarCache
from bist_hurst_regime.data.calendar import BIST_TZ, drop_unclosed_bars
from bist_hurst_regime.data.csv_provider import CSVDataProvider
from bist_hurst_regime.data.provider import Bars, DataIntegrityError, assert_no_cloned_series
from bist_hurst_regime.data.quality import QualityLevel, assess_data_quality
from bist_hurst_regime.data.resample import extract_intraday_1h_returns, resample_ohlcv
from bist_hurst_regime.synthetic import generate_gbm_returns, inject_price_jump, returns_to_prices


def _make_daily_df(n_days: int = 300, start: str = "2024-01-02", seed: int = 1) -> pd.DataFrame:
    dates = pd.bdate_range(start=start, periods=n_days)
    r = generate_gbm_returns(n_days - 1, mu=0.0005, sigma=0.015, seed=seed)
    close = returns_to_prices(r, s0=100.0)
    return pd.DataFrame(
        {
            "Open": close * 0.998,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.full(n_days, 1_000_000.0),
        },
        index=dates,
    )


def test_drop_unclosed_daily_bar_before_and_after_close() -> None:
    df = _make_daily_df(10, start="2025-05-05")
    last_day = df.index[-1]

    # Intraday 14:30 IST on the last trading day -> drop last bar
    intraday = datetime(last_day.year, last_day.month, last_day.day, 14, 30, tzinfo=BIST_TZ)
    trimmed = drop_unclosed_bars(df, "D", now=intraday)
    assert len(trimmed) == 9
    assert trimmed.index[-1] == df.index[-2]

    # After 18:15 IST -> keep last bar
    after_close = datetime(last_day.year, last_day.month, last_day.day, 18, 20, tzinfo=BIST_TZ)
    kept = drop_unclosed_bars(df, "D", now=after_close)
    assert len(kept) == 10
    assert kept.index[-1] == last_day


def test_resample_weekly_and_monthly_drops_unclosed_period() -> None:
    # 2025-01-02 (Thu) through 2025-03-19 (Wed)
    dates = pd.bdate_range("2025-01-02", "2025-03-19")
    df = pd.DataFrame(
        {"Open": 100.0, "High": 105.0, "Low": 95.0, "Close": np.linspace(100, 120, len(dates)), "Volume": 10.0},
        index=dates,
    )
    # On Wednesday 2025-03-19 19:00 IST: current week (ending Fri 2025-03-21) is NOT closed
    ref = datetime(2025, 3, 19, 19, 0, tzinfo=BIST_TZ)
    w = resample_ohlcv(df, "W", now=ref)
    assert w.index[-1] == pd.Timestamp("2025-03-14")
    # March month-end (2025-03-31) is NOT closed -> last closed month is Feb 2025
    m = resample_ohlcv(df, "M", now=ref)
    assert m.index[-1] == pd.Timestamp("2025-02-28")


def test_extract_intraday_1h_returns_excludes_overnight_gaps() -> None:
    # 20 trading days * 8 hourly bars/day (10:00..17:00), inject huge overnight jumps
    rows = []
    price = 100.0
    rng = np.random.default_rng(7)
    for day in pd.bdate_range("2025-02-03", periods=20):
        price *= 1.15  # artificial +15% overnight jump every night
        for hr in range(10, 18):
            price *= float(np.exp(rng.normal(0.0, 0.005)))
            rows.append((pd.Timestamp(day) + pd.Timedelta(hours=hr), price))
    df_1h = pd.DataFrame(rows, columns=["Date", "Close"]).set_index("Date")
    rets, ret_idx = extract_intraday_1h_returns(df_1h)
    # 20 days * 7 intra-day transitions = 140 returns (all 19 overnight gaps excluded!)
    assert len(rets) == 140
    assert len(ret_idx) == 140
    assert float(np.max(np.abs(rets))) < 0.05


def test_dq_gate_detects_corporate_action_stale_and_pre2020_limit() -> None:
    df = _make_daily_df(260, start="2024-01-02", seed=3)
    good = assess_data_quality(df, timeframe="D", window_bars=250)
    assert good.level == QualityLevel.GOOD
    assert good.ok

    # Inject -50% unadjusted split jump -> LOW + flag
    df_jump = df.copy()
    df_jump["Close"] = inject_price_jump(df["Close"].to_numpy(), 120, factor=0.5)
    bad_jump = assess_data_quality(df_jump, timeframe="D", window_bars=250)
    assert bad_jump.level == QualityLevel.LOW
    assert "suspected_unadjusted_corporate_action" in bad_jump.flags
    assert len(bad_jump.suspected_corporate_action_dates) == 1

    # Pre-2020 legitimate +15% move (within +-20% limit) must NOT be flagged
    df_pre = _make_daily_df(100, start="2019-01-02", seed=4)
    df_pre.iloc[50:, df_pre.columns.get_loc("Close")] *= 1.15
    pre_dq = assess_data_quality(df_pre, timeframe="D")
    assert "suspected_unadjusted_corporate_action" not in pre_dq.flags

    # Stale >20% zero returns -> LOW
    df_stale = df.copy()
    df_stale.iloc[:80, df_stale.columns.get_loc("Close")] = 100.0
    stale_dq = assess_data_quality(df_stale, timeframe="D", window_bars=250)
    assert stale_dq.level == QualityLevel.LOW
    assert "stale" in stale_dq.flags


def test_clone_guard_raises_data_integrity_error() -> None:
    df = _make_daily_df(100, seed=10)
    bars_map = {
        "THYAO": Bars(symbol="THYAO", interval="1d", df=df),
        "GARAN": Bars(symbol="GARAN", interval="1d", df=df.copy()),
    }
    with pytest.raises(DataIntegrityError, match="Cloned close series"):
        assert_no_cloned_series(bars_map)


def test_csv_provider_and_incremental_cache_with_splice_refresh(tmp_path: Path) -> None:
    df1 = _make_daily_df(60, start="2025-01-02", seed=21)
    df2 = _make_daily_df(60, start="2025-01-02", seed=22)
    (tmp_path / "THYAO.csv").write_text(df1.to_csv(), encoding="utf-8")
    (tmp_path / "GARAN.csv").write_text(df2.to_csv(), encoding="utf-8")

    csv_prov = CSVDataProvider(tmp_path)
    cache = DiskBarCache(tmp_path / "cache")
    cached_prov = CachedDataProvider(csv_prov, cache=cache)

    res1 = cached_prov.fetch_batch(["THYAO", "GARAN"], interval="1d", now=datetime(2025, 4, 1, 19, 0, tzinfo=BIST_TZ))
    assert set(res1.keys()) == {"THYAO", "GARAN"}
    assert len(res1["THYAO"].df) == 60

    # Simulate retroactive adjustment (split) on THYAO in upstream CSV -> must trigger full refresh
    df1_adj = df1.copy()
    df1_adj["Close"] *= 0.5
    (tmp_path / "THYAO.csv").write_text(df1_adj.to_csv(), encoding="utf-8")

    res2 = cached_prov.fetch_batch(["THYAO"], interval="1d", now=datetime(2025, 5, 1, 19, 0, tzinfo=BIST_TZ))
    np.testing.assert_allclose(res2["THYAO"].closes, df1_adj["Close"].to_numpy(), rtol=1e-6)


@pytest.mark.network
def test_yahoo_provider_distinct_series_live() -> None:
    from bist_hurst_regime.data.yahoo import YahooDataProvider

    prov = YahooDataProvider()
    res = prov.fetch_batch(["THYAO", "GARAN", "ASELS"], interval="1d", start="2025-01-01")
    assert len(res) == 3
    assert_no_cloned_series(res)
