"""Offline unit tests for calendar, resampling, DQ gate, cache, CSV provider, and clone guard."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bist_hurst_regime.data.cache import CachedDataProvider, CacheMeta, DiskBarCache
from bist_hurst_regime.data.calendar import BIST_TZ, drop_unclosed_bars
from bist_hurst_regime.data.csv_provider import CSVDataProvider
from bist_hurst_regime.data.fetch_control import fetch_hook
from bist_hurst_regime.data.provider import (
    Bars,
    DataIntegrityError,
    ProviderUnavailableError,
    assert_no_cloned_series,
)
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


class _RecordingProvider:
    """Offline mock DataProvider that records calls and slices in-memory frames."""

    def __init__(self, frames: dict[str, pd.DataFrame] | None = None) -> None:
        self.frames: dict[str, pd.DataFrame] = dict(frames or {})
        self.calls: list[tuple[list[str], str, str | None, str | None]] = []
        self.fail_on_start_before: str | None = None
        self.always_fail: bool = False

    def fetch_batch(
        self,
        symbols: list[str],
        *,
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
    ) -> dict[str, Bars]:
        self.calls.append((list(symbols), interval, start, end))
        if self.always_fail:
            raise ProviderUnavailableError("simulated outage")
        if (
            self.fail_on_start_before is not None
            and start is not None
            and start <= self.fail_on_start_before
        ):
            raise ProviderUnavailableError("simulated full-fetch outage")

        out: dict[str, Bars] = {}
        for sym in symbols:
            df = self.frames.get(sym)
            if df is None:
                continue
            sub = df.copy()
            if start is not None:
                sub = sub.loc[sub.index >= pd.Timestamp(start)]
            if end is not None:
                sub = sub.loc[sub.index <= pd.Timestamp(end)]
            if not sub.empty:
                out[sym] = Bars(symbol=sym, interval=interval, df=sub)
        return out


def test_post_ipo_symbol_not_refetched_after_coverage_recorded(tmp_path: Path) -> None:
    ipo_df = _make_daily_df(40, start="2022-06-01", seed=31)
    last_day = ipo_df.index[-1]
    upstream = _RecordingProvider({"AHGAZ": ipo_df})
    cache = DiskBarCache(tmp_path / "cache")
    prov = CachedDataProvider(upstream, cache=cache)

    scan1_now = datetime(last_day.year, last_day.month, last_day.day, 19, 0, tzinfo=BIST_TZ)
    res1 = prov.fetch_batch(["AHGAZ"], interval="1d", start="2020-01-01", now=scan1_now)
    assert "AHGAZ" in res1
    assert len(upstream.calls) == 1
    assert upstream.calls[0][2] == "2020-01-01"

    meta = cache.load_meta("AHGAZ", "1d")
    assert meta.covered_from == date(2020, 1, 1)
    assert meta.fetched_at is not None

    # Same day post-close: zero upstream calls
    res2 = prov.fetch_batch(
        ["AHGAZ"],
        interval="1d",
        start="2020-01-01",
        now=datetime(last_day.year, last_day.month, last_day.day, 20, 0, tzinfo=BIST_TZ),
    )
    assert len(res2["AHGAZ"].df) == len(ipo_df)
    assert len(upstream.calls) == 1

    # Next trading day: only incremental call (NOT full-history 2020-01-01)
    next_day = last_day + pd.Timedelta(days=1)
    prov.fetch_batch(
        ["AHGAZ"],
        interval="1d",
        start="2020-01-01",
        now=datetime(next_day.year, next_day.month, next_day.day, 19, 0, tzinfo=BIST_TZ),
    )
    assert len(upstream.calls) == 2
    assert upstream.calls[1][2] != "2020-01-01"
    assert upstream.calls[1][2] is not None and upstream.calls[1][2] > "2022-06-01"


def test_earlier_start_triggers_one_full_fetch_then_is_covered(tmp_path: Path) -> None:
    ipo_df = _make_daily_df(40, start="2022-06-01", seed=32)
    last_day = ipo_df.index[-1]
    ref_now = datetime(last_day.year, last_day.month, last_day.day, 19, 0, tzinfo=BIST_TZ)
    upstream = _RecordingProvider({"AKFYE": ipo_df})
    cache = DiskBarCache(tmp_path / "cache")
    prov = CachedDataProvider(upstream, cache=cache)

    prov.fetch_batch(["AKFYE"], interval="1d", start="2020-01-01", now=ref_now)
    assert len(upstream.calls) == 1
    assert cache.load_meta("AKFYE", "1d").covered_from == date(2020, 1, 1)

    # Genuinely earlier start -> triggers one full fetch
    prov.fetch_batch(["AKFYE"], interval="1d", start="2012-01-01", now=ref_now)
    assert len(upstream.calls) == 2
    assert upstream.calls[1][2] == "2012-01-01"
    assert cache.load_meta("AKFYE", "1d").covered_from == date(2012, 1, 1)

    # Repeat earlier start -> already covered, zero extra upstream calls
    prov.fetch_batch(["AKFYE"], interval="1d", start="2012-01-01", now=ref_now)
    assert len(upstream.calls) == 2


def test_full_fetch_outage_returns_cached_bars_with_warning(tmp_path: Path) -> None:
    ipo_df = _make_daily_df(30, start="2022-06-01", seed=33)
    cache = DiskBarCache(tmp_path / "cache")
    # Pre-seed legacy cache without metadata (triggers full fetch for 2020-01-01)
    cache.save(Bars(symbol="AHGAZ", interval="1d", df=ipo_df))

    upstream = _RecordingProvider({"AHGAZ": ipo_df})
    upstream.always_fail = True
    prov = CachedDataProvider(upstream, cache=cache)

    res = prov.fetch_batch(
        ["AHGAZ"],
        interval="1d",
        start="2020-01-01",
        now=datetime(2025, 5, 1, 19, 0, tzinfo=BIST_TZ),
    )
    assert "AHGAZ" in res
    np.testing.assert_allclose(res["AHGAZ"].closes, ipo_df["Close"].to_numpy(), rtol=1e-6)
    assert len(prov.last_warnings) == 1
    assert "stale_cache:1d" in prov.last_warnings[0]
    assert "AHGAZ" in prov.last_warnings[0]
    assert cache.load_meta("AHGAZ", "1d").covered_from is None


def test_splice_refetch_failure_keeps_cache_unmerged(tmp_path: Path) -> None:
    orig_df = _make_daily_df(40, start="2025-01-02", seed=34)
    cache = DiskBarCache(tmp_path / "cache")
    cache.save(
        Bars(symbol="THYAO", interval="1d", df=orig_df),
        meta=CacheMeta(
            covered_from=date(2025, 1, 2),
            fetched_at=datetime(2025, 2, 26, 19, 0, tzinfo=BIST_TZ),
        ),
    )

    # Upstream has split-adjusted closes + extra bars; fails on the full re-fetch
    split_df = _make_daily_df(45, start="2025-01-02", seed=34)
    split_df["Close"] = split_df["Close"] * 0.5
    upstream = _RecordingProvider({"THYAO": split_df})
    upstream.fail_on_start_before = "2025-01-10"
    prov = CachedDataProvider(upstream, cache=cache)

    res = prov.fetch_batch(
        ["THYAO"],
        interval="1d",
        start="2025-01-02",
        now=datetime(2025, 4, 1, 19, 0, tzinfo=BIST_TZ),
    )
    assert "THYAO" in res
    np.testing.assert_allclose(res["THYAO"].closes, orig_df["Close"].to_numpy(), rtol=1e-6)
    assert len(res["THYAO"].df) == len(orig_df)

    # On-disk cache must remain unmerged
    on_disk = cache.load("THYAO", "1d")
    assert on_disk is not None
    np.testing.assert_allclose(on_disk.closes, orig_df["Close"].to_numpy(), rtol=1e-6)
    assert any("stale_cache:1d" in w for w in prov.last_warnings)


def test_splice_refetch_preserves_long_history(tmp_path: Path) -> None:
    long_df = _make_daily_df(120, start="2012-01-02", seed=35)
    # Add recent dates so cache spans 2012..2025
    recent_df = _make_daily_df(30, start="2025-01-02", seed=36)
    full_old = pd.concat([long_df, recent_df])
    cache = DiskBarCache(tmp_path / "cache")
    cache.save(
        Bars(symbol="THYAO", interval="1d", df=full_old),
        meta=CacheMeta(
            covered_from=date(2012, 1, 2),
            fetched_at=datetime(2025, 2, 12, 19, 0, tzinfo=BIST_TZ),
        ),
    )

    # Split-adjusted full history on upstream
    full_split = full_old.copy()
    full_split["Close"] = full_split["Close"] * 0.5
    upstream = _RecordingProvider({"THYAO": full_split})
    prov = CachedDataProvider(upstream, cache=cache)

    # Dashboard scan requests only 6-year window (2020-01-02)
    res = prov.fetch_batch(
        ["THYAO"],
        interval="1d",
        start="2020-01-02",
        now=datetime(2025, 4, 1, 19, 0, tzinfo=BIST_TZ),
    )
    assert len(upstream.calls) == 2
    assert upstream.calls[1][2] == "2012-01-02"
    assert res["THYAO"].df.index[0].date() == date(2012, 1, 2)
    np.testing.assert_allclose(res["THYAO"].closes, full_split["Close"].to_numpy(), rtol=1e-6)


def test_partial_last_bar_is_not_a_splice(tmp_path: Path) -> None:
    full_df = _make_daily_df(25, start="2025-01-02", seed=37)
    cached_df = full_df.iloc[:20].copy()
    # Last cached bar was mid-session (differs by +15% from official close)
    cached_df.iloc[-1, cached_df.columns.get_loc("Close")] = (
        float(full_df.iloc[19]["Close"]) * 0.85
    )

    cache = DiskBarCache(tmp_path / "cache")
    cache.save(
        Bars(symbol="GARAN", interval="1d", df=cached_df),
        meta=CacheMeta(
            covered_from=date(2025, 1, 2),
            fetched_at=datetime(2025, 1, 29, 14, 0, tzinfo=BIST_TZ),
        ),
    )

    upstream = _RecordingProvider({"GARAN": full_df})
    prov = CachedDataProvider(upstream, cache=cache)

    res = prov.fetch_batch(
        ["GARAN"],
        interval="1d",
        start="2025-01-02",
        now=datetime(2025, 3, 1, 19, 0, tzinfo=BIST_TZ),
    )
    # Only incremental call; no false splice full re-fetch
    assert len(upstream.calls) == 1
    assert len(res["GARAN"].df) == 25
    np.testing.assert_allclose(res["GARAN"].closes, full_df["Close"].to_numpy(), rtol=1e-6)


def test_single_overlap_bar_still_detects_split(tmp_path: Path) -> None:
    old_df = _make_daily_df(20, start="2025-01-02", seed=38)
    last_ts = old_df.index[-1]
    cache = DiskBarCache(tmp_path / "cache")
    cache.save(
        Bars(symbol="ASELS", interval="1d", df=old_df),
        meta=CacheMeta(
            covered_from=date(2025, 1, 2),
            fetched_at=datetime(2025, 1, 29, 19, 0, tzinfo=BIST_TZ),
        ),
    )

    # Full adjusted series + holiday gap so only last_ts overlaps on incremental fetch
    adj_full = old_df.copy()
    adj_full["Close"] = adj_full["Close"] * 0.5
    post_holiday = _make_daily_df(3, start=(last_ts + pd.Timedelta(days=10)).strftime("%Y-%m-%d"), seed=39)
    post_holiday["Close"] = post_holiday["Close"] * 0.5
    combined_adj = pd.concat([adj_full, post_holiday])

    class _SingleOverlapProvider:
        def __init__(self) -> None:
            self.calls: list[str | None] = []

        def fetch_batch(
            self,
            symbols: list[str],
            *,
            interval: str = "1d",
            start: str | None = None,
            end: str | None = None,
        ) -> dict[str, Bars]:
            self.calls.append(start)
            if len(self.calls) == 1:
                # Return ONLY last_ts plus post_holiday bars (sole overlapping bar)
                sub = combined_adj.loc[combined_adj.index >= last_ts]
                return {"ASELS": Bars(symbol="ASELS", interval=interval, df=sub)}
            return {"ASELS": Bars(symbol="ASELS", interval=interval, df=combined_adj)}

    upstream = _SingleOverlapProvider()
    prov = CachedDataProvider(upstream, cache=cache)

    res = prov.fetch_batch(
        ["ASELS"],
        interval="1d",
        start="2025-01-02",
        now=datetime(2025, 3, 1, 19, 0, tzinfo=BIST_TZ),
    )
    assert len(upstream.calls) == 2
    np.testing.assert_allclose(res["ASELS"].closes, combined_adj["Close"].to_numpy(), rtol=1e-6)


def test_preclose_bar_refreshed_after_close_only_once(tmp_path: Path) -> None:
    df = _make_daily_df(20, start="2025-01-02", seed=40)
    today_ts = df.index[-1]
    intraday_df = df.copy()
    intraday_df.iloc[-1, intraday_df.columns.get_loc("Close")] = 110.0
    final_df = df.copy()
    final_df.iloc[-1, final_df.columns.get_loc("Close")] = 120.0

    upstream = _RecordingProvider({"THYAO": intraday_df})
    cache = DiskBarCache(tmp_path / "cache")
    prov = CachedDataProvider(upstream, cache=cache)

    # 1. Mid-session fetch at 14:00 IST
    t_1400 = datetime(today_ts.year, today_ts.month, today_ts.day, 14, 0, tzinfo=BIST_TZ)
    res1 = prov.fetch_batch(["THYAO"], interval="1d", start="2025-01-02", now=t_1400)
    assert float(res1["THYAO"].closes[-1]) == pytest.approx(110.0)
    assert len(upstream.calls) == 1

    # 2. Still before 18:15 (15:00 IST) -> served from cache
    t_1500 = datetime(today_ts.year, today_ts.month, today_ts.day, 15, 0, tzinfo=BIST_TZ)
    res2 = prov.fetch_batch(["THYAO"], interval="1d", start="2025-01-02", now=t_1500)
    assert float(res2["THYAO"].closes[-1]) == pytest.approx(110.0)
    assert len(upstream.calls) == 1

    # 3. After 18:15 (18:20 IST) -> refreshed incrementally with official close 120.0
    upstream.frames["THYAO"] = final_df
    t_1820 = datetime(today_ts.year, today_ts.month, today_ts.day, 18, 20, tzinfo=BIST_TZ)
    res3 = prov.fetch_batch(["THYAO"], interval="1d", start="2025-01-02", now=t_1820)
    assert float(res3["THYAO"].closes[-1]) == pytest.approx(120.0)
    assert len(upstream.calls) == 2

    # 4. Later post-close (19:00 IST) -> NOT downloaded again that day
    t_1900 = datetime(today_ts.year, today_ts.month, today_ts.day, 19, 0, tzinfo=BIST_TZ)
    res4 = prov.fetch_batch(["THYAO"], interval="1d", start="2025-01-02", now=t_1900)
    assert float(res4["THYAO"].closes[-1]) == pytest.approx(120.0)
    assert len(upstream.calls) == 2

    # 5. Legacy v0.1.0 cache (no meta file) -> refreshed once post-close, then cached
    cache.save(Bars(symbol="GARAN", interval="1d", df=intraday_df))
    upstream.frames["GARAN"] = final_df
    res_leg1 = prov.fetch_batch(["GARAN"], interval="1d", start="2025-01-02", now=t_1820)
    assert float(res_leg1["GARAN"].closes[-1]) == pytest.approx(120.0)
    assert len(upstream.calls) == 3
    res_leg2 = prov.fetch_batch(["GARAN"], interval="1d", start="2025-01-02", now=t_1900)
    assert float(res_leg2["GARAN"].closes[-1]) == pytest.approx(120.0)
    assert len(upstream.calls) == 3


def test_shrunken_history_does_not_replace_cache(tmp_path: Path) -> None:
    old_df = _make_daily_df(40, start="2015-01-02", seed=41)
    shrunk_df = _make_daily_df(40, start="2020-01-02", seed=42)

    cache = DiskBarCache(tmp_path / "cache")
    cache.save(Bars(symbol="THYAO", interval="1d", df=old_df))

    upstream = _RecordingProvider({"THYAO": shrunk_df})
    prov = CachedDataProvider(upstream, cache=cache)

    # Request earlier start -> triggers full fetch, upstream returns shrunken 2020 data
    res = prov.fetch_batch(
        ["THYAO"],
        interval="1d",
        start="2012-01-01",
        now=datetime(2025, 5, 1, 19, 0, tzinfo=BIST_TZ),
    )
    assert res["THYAO"].df.index[0].date() == date(2015, 1, 2)
    on_disk = cache.load("THYAO", "1d")
    assert on_disk is not None
    assert on_disk.df.index[0].date() == date(2015, 1, 2)
    # No coverage marker written for the shrunken response
    assert cache.load_meta("THYAO", "1d").covered_from is None


def test_missing_or_corrupt_meta_is_tolerated(tmp_path: Path) -> None:
    cache = DiskBarCache(tmp_path / "cache")
    assert cache.load_meta("THYAO", "1d") == CacheMeta()

    meta_path = tmp_path / "cache" / "THYAO_1d.meta.json"
    for bad_content in (
        "{not valid json",
        "[1, 2, 3]",
        '{"covered_from": "not-a-date"}',
        '{"covered_from": 12345}',
        '{"fetched_at": "invalid-dt"}',
    ):
        meta_path.write_text(bad_content, encoding="utf-8")
        assert cache.load_meta("THYAO", "1d") == CacheMeta()


def test_cold_cache_outage_raises_provider_unavailable(tmp_path: Path) -> None:
    upstream = _RecordingProvider()
    upstream.always_fail = True
    prov = CachedDataProvider(upstream, cache=DiskBarCache(tmp_path / "cache"))

    with pytest.raises(ProviderUnavailableError):
        prov.fetch_batch(
            ["THYAO", "GARAN"],
            interval="1d",
            start="2020-01-01",
            now=datetime(2025, 5, 1, 19, 0, tzinfo=BIST_TZ),
        )


def test_legacy_provider_signature_supported(tmp_path: Path) -> None:
    df = _make_daily_df(30, start="2025-01-02", seed=43)

    class _StrictFourArgProvider:
        def fetch_batch(
            self,
            symbols: list[str],
            *,
            interval: str = "1d",
            start: str | None = None,
            end: str | None = None,
        ) -> dict[str, Bars]:
            return {s: Bars(symbol=s, interval=interval, df=df) for s in symbols}

    prov = CachedDataProvider(_StrictFourArgProvider(), cache=DiskBarCache(tmp_path / "cache"))
    seen: list[str] = []
    with fetch_hook(seen.append):
        res = prov.fetch_batch(
            ["THYAO"],
            interval="1d",
            start="2025-01-02",
            now=datetime(2025, 3, 1, 19, 0, tzinfo=BIST_TZ),
        )
    assert "THYAO" in res
    assert len(res["THYAO"].df) == 30


def test_partial_incremental_outage_emits_stale_warning(tmp_path: Path) -> None:
    syms = [f"SYM{i}" for i in range(10)]
    cache = DiskBarCache(tmp_path / "cache")
    full_frames: dict[str, pd.DataFrame] = {}
    for idx, sym in enumerate(syms):
        df_full = _make_daily_df(25, start="2025-01-02", seed=50 + idx)
        full_frames[sym] = df_full
        cache.save(
            Bars(symbol=sym, interval="1d", df=df_full.iloc[:20].copy()),
            meta=CacheMeta(
                covered_from=date(2025, 1, 2),
                fetched_at=datetime(2025, 1, 29, 19, 0, tzinfo=BIST_TZ),
            ),
        )

    # Upstream returns incremental data for first 5 symbols and omits last 5 (partial outage)
    partial_upstream = _RecordingProvider({sym: full_frames[sym] for sym in syms[:5]})
    prov = CachedDataProvider(partial_upstream, cache=cache)

    res = prov.fetch_batch(
        syms,
        interval="1d",
        start="2025-01-02",
        now=datetime(2025, 3, 1, 19, 0, tzinfo=BIST_TZ),
    )
    assert set(res.keys()) == set(syms)
    for sym in syms[:5]:
        assert len(res[sym].df) == 25
    for sym in syms[5:]:
        assert len(res[sym].df) == 20
    assert len(prov.last_warnings) == 1
    warn = prov.last_warnings[0]
    assert "stale_cache:1d: 5 symbols" in warn
    for sym in syms[5:]:
        assert sym in warn
    for sym in syms[:5]:
        assert sym not in warn


def test_save_retries_meta_unlink_on_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    df = _make_daily_df(10, start="2025-01-02", seed=61)
    cache = DiskBarCache(tmp_path / "cache")
    meta = CacheMeta(
        covered_from=date(2025, 1, 2),
        fetched_at=datetime(2025, 1, 15, 19, 0, tzinfo=BIST_TZ),
    )
    cache.save(Bars(symbol="THYAO", interval="1d", df=df), meta=meta)

    orig_unlink = Path.unlink
    attempts = 0

    def flaky_unlink(self: Path, missing_ok: bool = False) -> None:
        nonlocal attempts
        if self.name.endswith(".meta.json"):
            attempts += 1
            if attempts <= 2:
                raise PermissionError("simulated Windows lock")
        orig_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", flaky_unlink)
    cache.save(Bars(symbol="THYAO", interval="1d", df=df), meta=meta)
    assert attempts == 3
    assert cache.load_meta("THYAO", "1d").covered_from == date(2025, 1, 2)


@pytest.mark.network
def test_yahoo_provider_distinct_series_live() -> None:
    from bist_hurst_regime.data.yahoo import YahooDataProvider

    prov = YahooDataProvider()
    res = prov.fetch_batch(["THYAO", "GARAN", "ASELS"], interval="1d", start="2025-01-01")
    assert len(res) == 3
    assert_no_cloned_series(res)
