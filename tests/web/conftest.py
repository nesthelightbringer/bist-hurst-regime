"""Offline synthetic fixtures for FastAPI web dashboard tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bist_hurst_regime.data.cache import DiskBarCache
from bist_hurst_regime.data.csv_provider import CSVDataProvider
from bist_hurst_regime.scanner import HistoryStore, RegimeScanner
from bist_hurst_regime.synthetic import (
    generate_fgn,
    generate_gbm_returns,
    inject_price_jump,
    returns_to_prices,
)
from bist_hurst_regime.universe import Universe, UniverseConstituent
from bist_hurst_regime.web import create_app


@pytest.fixture
def synthetic_universe() -> Universe:
    constituents = (
        UniverseConstituent("THYAO", "TURK HAVA YOLLARI", "XUHIZ", "XULAS", True, True, True),
        UniverseConstituent("GARAN", "GARANTI BANKASI", "XUMAL", "XBANK", True, True, True),
        UniverseConstituent("ASELS", "ASELSAN", "XUTEK", "XBLSM", True, True, True),
        UniverseConstituent("ENJSA", "ENERJISA ENERJI", "XUHIZ", "XELKT", False, True, True),
        UniverseConstituent("CANTE", "CAN2 TERMIK", "XUHIZ", "XELKT", False, False, True),
    )
    return Universe(
        name="XU100",
        symbols=tuple(c.symbol for c in constituents),
        constituents=constituents,
        as_of="2026-12-18",
        period="2026-Q4",
        source_url="test://synthetic",
    )


@pytest.fixture
def synthetic_csv_provider(tmp_path: Path) -> CSVDataProvider:
    dates = pd.bdate_range("2022-01-03", periods=860)
    specs = {
        "THYAO": generate_fgn(859, 0.84, seed=201) * 0.015 + 0.0005,
        "GARAN": generate_fgn(859, 0.50, seed=202) * 0.015 + 0.0004,
        "ASELS": generate_fgn(859, 0.18, seed=203) * 0.015 + 0.0003,
        "ENJSA": generate_gbm_returns(859, mu=0.001, sigma=0.016, seed=204),
        "CANTE": generate_fgn(859, 0.50, seed=205) * 0.015,
        "XU100": generate_gbm_returns(859, mu=0.0008, sigma=0.012, seed=206),
    }
    data_dir = tmp_path / "csvs"
    data_dir.mkdir(parents=True, exist_ok=True)
    for sym, rets in specs.items():
        closes = returns_to_prices(rets, s0=100.0)
        if sym == "CANTE":
            closes = inject_price_jump(closes, 780, factor=0.5)
        df = pd.DataFrame(
            {
                "Date": dates,
                "Open": closes * 0.999,
                "High": closes * 1.01,
                "Low": closes * 0.99,
                "Close": closes,
                "Volume": np.full(len(dates), 1_000_000.0),
            }
        )
        df.to_csv(data_dir / f"{sym}.csv", index=False)
    return CSVDataProvider(data_dir)


@pytest.fixture
def web_client(
    tmp_path: Path,
    synthetic_csv_provider: CSVDataProvider,
    synthetic_universe: Universe,
) -> TestClient:
    store = HistoryStore(tmp_path / "history.sqlite")
    cache = DiskBarCache(tmp_path / "cache")

    def _factory() -> RegimeScanner:
        return RegimeScanner(provider=synthetic_csv_provider, store=store, cache=cache)

    app = create_app(
        scanner_factory=_factory,
        store=store,
        cache=cache,
        universe=synthetic_universe,
    )
    return TestClient(app)
