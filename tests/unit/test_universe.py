"""Unit tests for official BIST100/XU050/XU030 universe loader and integrity checks."""

from __future__ import annotations

import ast
import hashlib
import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from bist_hurst_regime.universe import (
    MAX_FUTURE_DAYS,
    TABLE_SCHEMA,
    UniverseConstituent,
    UniverseTable,
    check_universe_integrity,
    is_official_index,
    load_active_table,
    load_universe,
    needs_universe_refresh,
    read_cached_table,
    read_packaged_table,
    universe_cache_dir,
    validate_rows,
    write_table,
)


def _packaged_as_of() -> date:
    pkg = read_packaged_table()
    raw = str(pkg.meta["as_of"])
    return datetime.strptime(raw, "%Y-%m-%d").date()


def _next_quarter_start(day: date) -> date:
    q = (day.month - 1) // 3 + 1
    if q == 4:
        return date(day.year + 1, 1, 1)
    return date(day.year, q * 3 + 1, 1)


def _make_table_with_date(
    base: UniverseTable,
    as_of: date,
    *,
    swap_symbol: tuple[str, str] | None = None,
) -> UniverseTable:
    rows = list(base.rows)
    if swap_symbol is not None:
        old_sym, new_sym = swap_symbol
        rows = [
            UniverseConstituent(
                symbol=new_sym,
                name=f"{new_sym} CORP",
                main_sector=r.main_sector,
                sub_sector=r.sub_sector,
                xu030=r.xu030,
                xu050=r.xu050,
                xu100=r.xu100,
            )
            if r.symbol == old_sym
            else r
            for r in rows
        ]
    quarter = (as_of.month - 1) // 3 + 1
    meta = dict(base.meta)
    meta["schema"] = TABLE_SCHEMA
    meta["as_of"] = as_of.isoformat()
    meta["period"] = f"{as_of.year}-Q{quarter}"
    return UniverseTable(rows=tuple(rows), meta=meta, origin="cached")


def test_official_universe_counts_and_subset_invariants() -> None:
    ref_day = _packaged_as_of()
    errors = check_universe_integrity(today=ref_day)
    assert errors == []

    u100 = load_universe("XU100", today=ref_day)
    u50 = load_universe("XU050", today=ref_day)
    u30 = load_universe("XU030", today=ref_day)

    assert len(u100.symbols) == 100
    assert len(u50.symbols) == 50
    assert len(u30.symbols) == 30
    assert set(u30.symbols).issubset(set(u50.symbols))
    assert set(u50.symbols).issubset(set(u100.symbols))
    assert u100.stale_warning is None
    assert u100.source_origin == "packaged"
    assert "THYAO" in u30.symbols

    # Alias BIST100 == XU100
    assert load_universe("BIST100", today=ref_day).symbols == u100.symbols
    assert is_official_index("XU100") is True
    assert is_official_index("bist50") is True
    assert is_official_index(" xu030 ") is True
    assert is_official_index("custom.csv") is False
    assert is_official_index(Path("tickers.csv")) is False


def test_universe_sector_filter_and_staleness_warning() -> None:
    ref_day = _packaged_as_of()
    banks = load_universe("XU100", sector="XBANK", today=ref_day)
    assert len(banks.symbols) >= 4
    assert "AKBNK" in banks.symbols
    assert "GARAN" in banks.symbols
    assert "THYAO" not in banks.symbols

    # Past 100 days triggers staleness warning
    stale_age = load_universe("XU100", today=ref_day + timedelta(days=105))
    assert stale_age.stale_warning is not None
    assert "days old" in stale_age.stale_warning
    assert "bist-hurst universe update" in stale_age.stale_warning

    # Quarter rollover triggers staleness warning even if < 100 days old
    rollover_day = _next_quarter_start(ref_day)
    stale_q = load_universe("XU100", today=rollover_day)
    assert stale_q.stale_warning is not None
    assert "days old" in stale_q.stale_warning
    assert "bist-hurst universe update" in stale_q.stale_warning


def test_custom_universe_file(tmp_path: Path) -> None:
    f = tmp_path / "my_list.csv"
    f.write_text("# comment\nsymbol\nTHYAO.IS\nGARAN\nASELS\nTHYAO\n", encoding="utf-8")
    uni = load_universe(f)
    assert uni.symbols == ("THYAO", "GARAN", "ASELS")
    assert uni.period == "custom"
    assert uni.source_origin == "custom"

    with pytest.raises(ValueError):
        load_universe("NONEXISTENT_INDEX")


def test_loader_is_offline_by_construction() -> None:
    # Autouse conftest blocks urllib.request.urlopen with AssertionError;
    # load_universe must succeed without touching the network.
    ref_day = _packaged_as_of()
    uni = load_universe("XU100", today=ref_day)
    assert len(uni.symbols) == 100

    # Verify statically that loader.py never imports updater.py or urllib
    import bist_hurst_regime.universe.loader as loader_mod

    loader_path = Path(loader_mod.__file__ or "")
    tree = ast.parse(loader_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.add(node.module)
    assert not any("updater" in name or "urllib" in name for name in imported)


def test_cached_table_precedence_newer_wins_older_or_tied_loses() -> None:
    pkg = read_packaged_table()
    pkg_date = _packaged_as_of()
    cache_dir = universe_cache_dir()

    # Pick a non-XU050 XU100 constituent to swap so we can observe which table won
    target_sym = next(r.symbol for r in pkg.rows if r.xu100 and not r.xu050)

    # 1. Newer local wins
    newer_date = pkg_date + timedelta(days=5)
    newer_tbl = _make_table_with_date(pkg, newer_date, swap_symbol=(target_sym, "NEW01"))
    write_table(cache_dir, newer_tbl)

    active = load_active_table(today=newer_date)
    assert active.origin == "cached"
    assert active.meta["as_of"] == newer_date.isoformat()
    uni = load_universe("XU100", today=newer_date)
    assert uni.source_origin == "cached"
    assert "NEW01" in uni.symbols
    assert target_sym not in uni.symbols

    # 2. Tied as_of prefers packaged
    tied_tbl = _make_table_with_date(pkg, pkg_date, swap_symbol=(target_sym, "TIE01"))
    write_table(cache_dir, tied_tbl)

    active_tied = load_active_table(today=pkg_date)
    assert active_tied.origin == "packaged"
    assert "TIE01" not in {r.symbol for r in active_tied.rows}

    # 3. Older local loses to packaged
    older_date = pkg_date - timedelta(days=3)
    older_tbl = _make_table_with_date(pkg, older_date, swap_symbol=(target_sym, "OLD01"))
    write_table(cache_dir, older_tbl)

    active_older = load_active_table(today=pkg_date)
    assert active_older.origin == "packaged"
    assert "OLD01" not in {r.symbol for r in active_older.rows}


def test_invalid_cached_tables_fall_back_to_packaged(caplog: pytest.LogCaptureFixture) -> None:
    pkg = read_packaged_table()
    pkg_date = _packaged_as_of()
    newer_date = pkg_date + timedelta(days=5)
    cache_dir = universe_cache_dir()
    csv_path = cache_dir / "bist_indices.csv"
    meta_path = cache_dir / "metadata.json"

    valid_newer = _make_table_with_date(pkg, newer_date)

    # 1. Corrupt JSON
    write_table(cache_dir, valid_newer)
    meta_path.write_text("{not valid json", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="bist_hurst_regime.universe"):
        assert read_cached_table(today=newer_date) is None
    assert load_active_table(today=newer_date).origin == "packaged"

    # 2. Bad csv_sha256 hash
    write_table(cache_dir, valid_newer)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["csv_sha256"] = "0" * 64
    meta_path.write_text(json.dumps(meta) + "\n", encoding="utf-8")
    assert read_cached_table(today=newer_date) is None
    assert load_active_table(today=newer_date).origin == "packaged"

    # 3. 99 rows (even with matching sha256)
    write_table(cache_dir, valid_newer)
    csv_lines = csv_path.read_text(encoding="utf-8").splitlines()
    truncated_bytes = ("\n".join(csv_lines[:-1]) + "\n").encode("utf-8")
    csv_path.write_bytes(truncated_bytes)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["csv_sha256"] = hashlib.sha256(truncated_bytes).hexdigest()
    meta_path.write_text(json.dumps(meta) + "\n", encoding="utf-8")
    assert read_cached_table(today=newer_date) is None
    assert load_active_table(today=newer_date).origin == "packaged"

    # 4. Wrong schema (int mismatch and bool True != int 1)
    for bad_schema in (TABLE_SCHEMA + 1, True, "1"):
        write_table(cache_dir, valid_newer)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["schema"] = bad_schema
        meta_path.write_text(json.dumps(meta) + "\n", encoding="utf-8")
        assert read_cached_table(today=newer_date) is None

    # 5. Far-future date (> max(today, date.today()) + MAX_FUTURE_DAYS)
    far_future = max(newer_date, date.today()) + timedelta(days=MAX_FUTURE_DAYS + 1)
    far_tbl = _make_table_with_date(pkg, far_future)
    write_table(cache_dir, far_tbl)
    assert read_cached_table(today=newer_date) is None
    assert load_active_table(today=newer_date).origin == "packaged"

    # 6. Validate rows rejects duplicate symbols too
    dup_rows = list(pkg.rows[:-1]) + [pkg.rows[0]]
    assert validate_rows(dup_rows) != []


def test_needs_universe_refresh_rules() -> None:
    # Quarter rollover: 31 Dec -> 1 Jan
    assert needs_universe_refresh({"as_of": "2026-12-31"}, date(2027, 1, 1)) is True
    assert needs_universe_refresh({"as_of": "2027-03-31"}, date(2027, 4, 1)) is True

    # Same quarter and < 30 days old -> not due
    assert needs_universe_refresh({"as_of": "2026-10-05"}, date(2026, 10, 20)) is False

    # Boundary: 29 days vs 30 days in same quarter
    assert needs_universe_refresh({"as_of": "2026-10-01"}, date(2026, 10, 30)) is False
    assert needs_universe_refresh({"as_of": "2026-10-01"}, date(2026, 10, 31)) is True

    # Future as_of (next-session effective date) -> not due
    assert needs_universe_refresh({"as_of": "2026-12-22"}, date(2026, 12, 21)) is False
    assert needs_universe_refresh({"as_of": "2027-01-04"}, date(2026, 12, 31)) is False

    # Missing or invalid as_of -> due
    assert needs_universe_refresh({}, date(2026, 12, 21)) is True
    assert needs_universe_refresh({"as_of": ""}, date(2026, 12, 21)) is True
    assert needs_universe_refresh({"as_of": "not-a-date"}, date(2026, 12, 21)) is True
    assert needs_universe_refresh({"as_of": None}, date(2026, 12, 21)) is True
