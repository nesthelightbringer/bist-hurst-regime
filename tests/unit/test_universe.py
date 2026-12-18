"""Unit tests for official BIST100/XU050/XU030 universe loader and integrity checks."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from bist_hurst_regime.universe import check_universe_integrity, load_universe


def test_official_universe_counts_and_subset_invariants() -> None:
    errors = check_universe_integrity(today=date(2026, 12, 18))
    assert errors == []

    u100 = load_universe("XU100", today=date(2026, 12, 18))
    u50 = load_universe("XU050", today=date(2026, 12, 18))
    u30 = load_universe("XU030", today=date(2026, 12, 18))

    assert len(u100.symbols) == 100
    assert len(u50.symbols) == 50
    assert len(u30.symbols) == 30
    assert set(u30.symbols).issubset(set(u50.symbols))
    assert set(u50.symbols).issubset(set(u100.symbols))
    assert u100.stale_warning is None
    assert "THYAO" in u30.symbols

    # Alias BIST100 == XU100
    assert load_universe("BIST100", today=date(2026, 12, 18)).symbols == u100.symbols


def test_universe_sector_filter_and_staleness_warning() -> None:
    banks = load_universe("XU100", sector="XBANK", today=date(2026, 12, 18))
    assert len(banks.symbols) >= 4
    assert "AKBNK" in banks.symbols
    assert "GARAN" in banks.symbols
    assert "THYAO" not in banks.symbols

    stale = load_universe("XU100", today=date(2027, 6, 1))
    assert stale.stale_warning is not None
    assert "days old" in stale.stale_warning


def test_custom_universe_file(tmp_path: Path) -> None:
    f = tmp_path / "my_list.csv"
    f.write_text("# comment\nsymbol\nTHYAO.IS\nGARAN\nASELS\nTHYAO\n", encoding="utf-8")
    uni = load_universe(f)
    assert uni.symbols == ("THYAO", "GARAN", "ASELS")
    assert uni.period == "custom"

    with pytest.raises(ValueError):
        load_universe("NONEXISTENT_INDEX")
