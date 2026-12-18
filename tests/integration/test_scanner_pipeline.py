"""Offline end-to-end integration tests for RegimeScanner, SQLite store, and exporters."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bist_hurst_regime.core.regime import Regime
from bist_hurst_regime.data.calendar import BIST_TZ
from bist_hurst_regime.data.csv_provider import CSVDataProvider
from bist_hurst_regime.data.quality import QualityLevel
from bist_hurst_regime.scanner import (
    HistoryStore,
    RegimeScanner,
    ScanConfig,
    export_csv,
    export_json,
)
from bist_hurst_regime.synthetic import (
    generate_fgn,
    generate_gbm_returns,
    inject_price_jump,
    returns_to_prices,
)


def _write_synthetic_universe(tmp_path: Path) -> CSVDataProvider:
    dates = pd.bdate_range("2022-01-03", periods=900)
    specs = {
        "PERS": generate_fgn(899, 0.85, seed=101) * 0.015 + 0.0005,
        "ANTI": generate_fgn(899, 0.18, seed=102) * 0.015 + 0.0005,
        "WALK": generate_fgn(899, 0.50, seed=103) * 0.015 + 0.0005,
        "DRIFT": generate_gbm_returns(899, mu=0.002, sigma=0.018, seed=104),
        "JUMP": generate_fgn(899, 0.50, seed=105) * 0.015,
        "XU100": generate_gbm_returns(899, mu=0.001, sigma=0.014, seed=106),
    }
    for sym, rets in specs.items():
        closes = returns_to_prices(rets, s0=100.0)
        if sym == "JUMP":
            closes = inject_price_jump(closes, 800, factor=0.5)
        df = pd.DataFrame(
            {
                "Date": dates,
                "Open": closes * 0.999,
                "High": closes * 1.01,
                "Low": closes * 0.99,
                "Close": closes,
                "Volume": np.full(len(dates), 500_000.0),
            }
        )
        df.to_csv(tmp_path / f"{sym}.csv", index=False)
    return CSVDataProvider(tmp_path)


def test_scanner_deterministic_pipeline_store_and_exports(tmp_path: Path) -> None:
    provider = _write_synthetic_universe(tmp_path)
    store = HistoryStore(tmp_path / "history.sqlite")
    scanner = RegimeScanner(provider=provider, store=store)

    cfg = ScanConfig(
        symbols=("PERS", "ANTI", "WALK", "DRIFT", "JUMP"),
        timeframes=("D", "W"),
        null_mode="wild",
        n_boot=99,
        seed=20261218,
        use_cache=False,
        save_history=True,
    )
    ref_now = datetime(2025, 12, 31, 19, 0, tzinfo=BIST_TZ)

    res1 = scanner.run(cfg, now=ref_now)
    res2 = scanner.run(cfg, now=ref_now)

    # Identical deterministic outputs across two runs on the same data
    assert len(res1.signals) == 10  # 5 tickers x 2 TFs
    assert [s.to_dict() for s in res1.signals] == [s.to_dict() for s in res2.signals]
    assert [t.to_dict() for t in res1.transitions] == [t.to_dict() for t in res2.transitions]

    by_key = {(s.symbol, s.timeframe): s for s in res1.signals}
    assert by_key[("PERS", "D")].regime == Regime.PERSISTENT
    assert by_key[("ANTI", "D")].regime == Regime.ANTI_PERSISTENT
    assert by_key[("JUMP", "D")].dq_level == QualityLevel.LOW
    assert by_key[("JUMP", "D")].regime == Regime.INSUFFICIENT
    # Relative direction vs XU100 is populated
    assert by_key[("PERS", "D")].relative_sign in ("UP", "DOWN", "FLAT")
    assert by_key[("PERS", "D")].fdr_q is not None

    # SQLite audit history stored both runs
    scans = store.list_scans()
    assert len(scans) == 2

    # Atomic CSV & JSON exports
    csv_out = export_csv(res1, tmp_path / "out.csv")
    json_out = export_json(res1, tmp_path / "out.json")
    assert len(pd.read_csv(csv_out)) == 10
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert parsed["signal_count"] == 10

    # Single-ticker profile with full rolling history
    prof = scanner.analyze_ticker("PERS", timeframes=("D", "W"), config=cfg, now=ref_now)
    assert prof.symbol == "PERS"
    assert len(prof.signals) == 2
    assert "D" in prof.histories
    roll_dates, roll_res = prof.histories["D"]
    assert len(roll_dates) == len(roll_res.h_dfa) > 500


def test_experimental_timeframe_requires_opt_in(tmp_path: Path) -> None:
    provider = _write_synthetic_universe(tmp_path)
    scanner = RegimeScanner(provider=provider)
    with pytest.raises(ValueError, match="experimental"):
        scanner.run(ScanConfig(symbols=("PERS",), timeframes=("1H",), save_history=False))
