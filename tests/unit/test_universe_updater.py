"""Offline unit tests for Borsa Istanbul universe updater, parser, differ, writer, and script."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import threading
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from bist_hurst_regime.data.cache import DiskBarCache
from bist_hurst_regime.data.fetch_control import fetch_hook
from bist_hurst_regime.scanner.scan import ScanCancelledError
from bist_hurst_regime.universe import loader as universe_loader
from bist_hurst_regime.universe import updater as universe_updater
from bist_hurst_regime.universe.loader import (
    MAX_FUTURE_DAYS,
    TABLE_SCHEMA,
    UNIVERSE_DIR_ENV,
    UniverseConstituent,
    UniverseTable,
    load_active_table,
    read_cached_table,
    read_packaged_table,
    universe_cache_dir,
)
from bist_hurst_regime.universe.updater import (
    MAX_DOWNLOAD_BYTES,
    REFRESH_STATE_FILENAME,
    UniverseUpdateError,
    auto_refresh_universe,
    compute_diff,
    download_source,
    parse_source,
    update_packaged,
    update_universe,
    write_table,
)


class _FakeHTTPResponse:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)

    def read(self, amt: int = -1) -> bytes:
        return self._buf.read(amt)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


def _build_bist_csv(
    rows: tuple[UniverseConstituent, ...],
    as_of: date,
    *,
    extra_index_by_sym: dict[str, list[str]] | None = None,
    override_sectors: dict[str, tuple[str, str]] | None = None,
    date_overrides: dict[tuple[str, str], date] | None = None,
    add_raw_rows: list[str] | None = None,
    include_bom: bool = False,
    suffix: str = ".E",
) -> bytes:
    """Synthesize a Borsa Istanbul semicolon-delimited constituent CSV."""
    lines = [
        "PAY KODU;PAY ADI;ENDEKS KODU;ENDEKS ADI;INDEX NAME;TARIH",
        "SHARE CODE;SHARE NAME;INDEX CODE;INDEX NAME TR;INDEX NAME EN;DATE",
    ]

    def _fmt(d: date) -> str:
        return d.strftime("%d/%m/%Y")

    for c in rows:
        main_s, sub_s = (override_sectors or {}).get(c.symbol, (c.main_sector, c.sub_sector))
        codes: list[str] = []
        if c.xu100:
            codes.append("XU100")
        if c.xu050:
            codes.append("XU050")
        if c.xu030:
            codes.append("XU030")
        if main_s:
            codes.append(main_s)
        if sub_s:
            codes.append(sub_s)
        for extra in (extra_index_by_sym or {}).get(c.symbol, []):
            codes.append(extra)

        for code in codes:
            row_date = (date_overrides or {}).get((c.symbol, code), as_of)
            lines.append(f"{c.symbol}{suffix};{c.name};{code};TR {code};EN {code};{_fmt(row_date)}")

    if add_raw_rows:
        lines.extend(add_raw_rows)

    text = "\r\n".join(lines) + "\r\n"
    return text.encode("utf-8-sig" if include_bom else "utf-8")


def _packaged_as_of() -> date:
    pkg = read_packaged_table()
    return datetime.strptime(str(pkg.meta["as_of"]), "%Y-%m-%d").date()


def _same_quarter_pair(base: date) -> tuple[date, date]:
    """Return ``(prev_day, next_day)`` guaranteed to lie in the same quarter and <= base + 1d."""
    if base.day == 1 and base.month in (1, 4, 7, 10):
        return base, base + timedelta(days=1)
    return base - timedelta(days=1), base


def _load_script_module() -> Any:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "update_universe.py"
    spec = importlib.util.spec_from_file_location("update_universe_script", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# 1. Valid file parses; XILTM, XAKUR, XGSYO, XYORT are mapped
def test_parse_valid_source_and_updated_sector_codes() -> None:
    pkg = read_packaged_table()
    pkg_date = _packaged_as_of()
    next_day = pkg_date + timedelta(days=1)

    s0, s1, s2, s3, s4 = [r.symbol for r in pkg.rows[:5]]
    overrides = {
        s0: ("XUHIZ", "XILTM"),
        s1: ("XUHIZ", "XILTM"),
        s2: ("XUMAL", "XAKUR"),
        s3: ("XUTEK", "XGSYO"),
        s4: ("XUTEK", "XYORT"),
    }
    raw = _build_bist_csv(
        pkg.rows,
        next_day,
        override_sectors=overrides,
        include_bom=True,
    )
    table, notices = parse_source(raw, previous=pkg, today=next_day)
    assert notices == ()
    assert table.meta["as_of"] == next_day.isoformat()
    assert table.meta["schema"] == TABLE_SCHEMA

    by_sym = {r.symbol: r for r in table.rows}
    assert by_sym[s0].sub_sector == "XILTM"
    assert by_sym[s1].sub_sector == "XILTM"
    assert by_sym[s2].sub_sector == "XAKUR"
    assert by_sym[s3].sub_sector == "XGSYO"
    assert by_sym[s4].sub_sector == "XYORT"


# 2. Wrong counts, broken subset, mixed dates, HTML body, oversized body, future/older rejected
def test_parse_rejects_invalid_payloads(monkeypatch: pytest.MonkeyPatch) -> None:
    pkg = read_packaged_table()
    pkg_date = _packaged_as_of()
    valid_day = pkg_date + timedelta(days=1)

    # Wrong count: 99 XU100
    raw_99 = _build_bist_csv(pkg.rows[:-1], valid_day)
    with pytest.raises(UniverseUpdateError, match="100"):
        parse_source(raw_99, previous=pkg, today=valid_day)

    # Broken subset: XU030 symbol not in XU050
    bad_rows = list(pkg.rows)
    non_50_idx = next(i for i, r in enumerate(bad_rows) if r.xu100 and not r.xu050)
    xu30_idx = next(i for i, r in enumerate(bad_rows) if r.xu030)
    c_non50 = bad_rows[non_50_idx]
    c_30 = bad_rows[xu30_idx]
    bad_rows[non_50_idx] = UniverseConstituent(
        c_non50.symbol, c_non50.name, c_non50.main_sector, c_non50.sub_sector, True, False, True
    )
    bad_rows[xu30_idx] = UniverseConstituent(
        c_30.symbol, c_30.name, c_30.main_sector, c_30.sub_sector, False, True, True
    )
    raw_bad_subset = _build_bist_csv(tuple(bad_rows), valid_day)
    with pytest.raises(UniverseUpdateError, match="subset"):
        parse_source(raw_bad_subset, previous=pkg, today=valid_day)

    # Mixed dates across XU100/XU050/XU030
    first_sym = pkg.rows[0].symbol
    raw_mixed = _build_bist_csv(
        pkg.rows,
        valid_day,
        date_overrides={(first_sym, "XU100"): valid_day + timedelta(days=1)},
    )
    with pytest.raises(UniverseUpdateError, match="single effective date"):
        parse_source(raw_mixed, previous=pkg, today=valid_day)

    # HTML error page body
    html_body = b"<!DOCTYPE html><html><body><h1>503 Maintenance</h1></body></html>"
    with pytest.raises(UniverseUpdateError):
        parse_source(html_body, previous=pkg, today=valid_day)

    # Malformed trailing row (< 6 columns)
    raw_malformed = _build_bist_csv(pkg.rows, valid_day, add_raw_rows=["BROKEN;ROW;ONLY3"])
    with pytest.raises(UniverseUpdateError, match="6 columns"):
        parse_source(raw_malformed, previous=pkg, today=valid_day)

    # Invalid ticker symbol format
    bad_sym_rows = list(pkg.rows)
    bad_sym_rows[0] = UniverseConstituent(
        "INVALID_LONG!", "BAD", "XUSIN", "XGIDA", bad_sym_rows[0].xu030, bad_sym_rows[0].xu050, True
    )
    raw_bad_sym = _build_bist_csv(tuple(bad_sym_rows), valid_day, suffix="")
    with pytest.raises(UniverseUpdateError, match="Invalid ticker symbol"):
        parse_source(raw_bad_sym, previous=pkg, today=valid_day)

    # Oversized body in parse_source and download_source
    oversized = b"A" * (MAX_DOWNLOAD_BYTES + 1)
    with pytest.raises(UniverseUpdateError, match="maximum"):
        parse_source(oversized, previous=pkg, today=valid_day)

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=8.0: _FakeHTTPResponse(oversized),
    )
    with pytest.raises(UniverseUpdateError, match="maximum"):
        download_source()

    # Future date > MAX_FUTURE_DAYS ahead
    too_far = valid_day + timedelta(days=MAX_FUTURE_DAYS + 1)
    raw_future = _build_bist_csv(pkg.rows, too_far)
    with pytest.raises(UniverseUpdateError, match="ahead"):
        parse_source(raw_future, previous=pkg, today=valid_day)

    # Older than active table
    older_day = pkg_date - timedelta(days=1)
    raw_older = _build_bist_csv(pkg.rows, older_day)
    with pytest.raises(UniverseUpdateError, match="older"):
        parse_source(raw_older, previous=pkg, today=valid_day)


# 3. Interim swap gives exact diff; date-only change has has_changes == False
def test_compute_diff_interim_swap_and_date_only() -> None:
    pkg = read_packaged_table()
    pkg_date = _packaged_as_of()
    next_day = pkg_date + timedelta(days=1)

    # Date-only change (same rows, same quarter, only as_of changes)
    raw_same = _build_bist_csv(pkg.rows, next_day)
    same_tbl, _ = parse_source(raw_same, previous=pkg, today=next_day)
    same_tbl_same_q = UniverseTable(
        rows=same_tbl.rows,
        meta={**same_tbl.meta, "period": pkg.meta["period"]},
        origin="cached",
    )
    diff_same = compute_diff(pkg, same_tbl_same_q)
    assert diff_same.has_membership_changes is False
    assert diff_same.has_changes is False

    # Interim swap: replace one XU100-only stock and rename another constituent
    out_sym = next(r.symbol for r in pkg.rows if r.xu100 and not r.xu050)
    rename_sym = next(r.symbol for r in pkg.rows if r.symbol != out_sym)
    swapped_rows = [
        UniverseConstituent(
            symbol="ZZNEW",
            name="SECRET EXTERNAL CO NAME",
            main_sector="XUSIN",
            sub_sector="XGIDA",
            xu030=False,
            xu050=False,
            xu100=True,
        )
        if r.symbol == out_sym
        else (
            UniverseConstituent(
                symbol=r.symbol,
                name="RENAMED EXTERNAL TITLE",
                main_sector=r.main_sector,
                sub_sector=r.sub_sector,
                xu030=r.xu030,
                xu050=r.xu050,
                xu100=r.xu100,
            )
            if r.symbol == rename_sym
            else r
        )
        for r in pkg.rows
    ]
    raw_swap = _build_bist_csv(tuple(swapped_rows), next_day)
    swap_tbl, _ = parse_source(raw_swap, previous=pkg, today=next_day)
    diff = compute_diff(pkg, swap_tbl)

    assert diff.has_membership_changes is True
    assert diff.has_changes is True
    assert diff.indices["XU100"].added == ("ZZNEW",)
    assert diff.indices["XU100"].removed == (out_sym,)
    assert diff.indices["XU050"].added == ()
    assert diff.indices["XU050"].removed == ()
    assert diff.name_changes == (rename_sym,)

    as_dict = diff.to_dict()
    assert as_dict["has_membership_changes"] is True
    assert as_dict["has_changes"] is True

    md = diff.to_markdown()
    assert "| Index | Added | Removed | Count |" in md
    assert "ZZNEW" in md
    assert out_sym in md
    assert rename_sym in md
    # Never leak external company names into PR markdown
    assert "SECRET EXTERNAL CO NAME" not in md
    assert "RENAMED EXTERNAL TITLE" not in md


# 4. Renamed sector code keeps old value and adds a notice
def test_renamed_sector_code_keeps_previous_and_adds_notice() -> None:
    pkg = read_packaged_table()
    pkg_date = _packaged_as_of()
    next_day = pkg_date + timedelta(days=1)

    with_both = [r for r in pkg.rows if r.main_sector and r.sub_sector]
    assert len(with_both) >= 2
    c_sub, c_main = with_both[0], with_both[1]

    raw = _build_bist_csv(
        pkg.rows,
        next_day,
        override_sectors={
            c_sub.symbol: (c_sub.main_sector, "XUNKNOWN_SUB"),
            c_main.symbol: ("XUNKNOWN_MAIN", c_main.sub_sector),
        },
    )
    table, notices = parse_source(raw, previous=pkg, today=next_day)
    by_sym = {r.symbol: r for r in table.rows}

    assert by_sym[c_sub.symbol].main_sector == c_sub.main_sector
    assert by_sym[c_sub.symbol].sub_sector == c_sub.sub_sector
    assert by_sym[c_main.symbol].main_sector == c_main.main_sector
    assert by_sym[c_main.symbol].sub_sector == c_main.sub_sector
    assert any(c_sub.symbol in n and "sub_sector" in n for n in notices)
    assert any(c_main.symbol in n and "main_sector" in n for n in notices)

    # Brand new stock with unknown sub_sector gets "" and no fallback notice
    out_sym = next(r.symbol for r in pkg.rows if r.xu100 and not r.xu050)
    swapped = tuple(
        UniverseConstituent("NEWCO", "NEWCO AS", "XUSIN", "XUNKNOWN", False, False, True)
        if r.symbol == out_sym
        else r
        for r in pkg.rows
    )
    raw_new = _build_bist_csv(swapped, next_day)
    tbl_new, notices_new = parse_source(raw_new, previous=pkg, today=next_day)
    by_sym_new = {r.symbol: r for r in tbl_new.rows}
    assert by_sym_new["NEWCO"].main_sector == "XUSIN"
    assert by_sym_new["NEWCO"].sub_sector == ""
    assert not any("NEWCO" in n for n in notices_new)


# 5. Output is LF only; replacement retries after PermissionError; no temp files remain
def test_write_table_lf_only_retries_permission_error_and_cleans_temps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pkg = read_packaged_table()
    target_dir = tmp_path / "out"

    real_replace = os.replace
    attempts: dict[str, int] = {}

    def _flaky_replace(src: Any, dst: Any) -> None:
        key = Path(dst).name
        attempts[key] = attempts.get(key, 0) + 1
        if attempts[key] <= 2:
            raise PermissionError("Simulated Windows file lock")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _flaky_replace)

    write_table(target_dir, pkg)

    csv_bytes = (target_dir / "bist_indices.csv").read_bytes()
    meta_bytes = (target_dir / "metadata.json").read_bytes()
    assert b"\r" not in csv_bytes
    assert b"\r" not in meta_bytes
    assert attempts["bist_indices.csv"] == 3
    assert attempts["metadata.json"] == 3

    meta = json.loads(meta_bytes.decode("utf-8"))
    assert meta["schema"] == TABLE_SCHEMA
    assert isinstance(meta["csv_sha256"], str) and len(meta["csv_sha256"]) == 64

    # No leftover temporary files
    files = sorted(p.name for p in target_dir.iterdir())
    assert files == ["bist_indices.csv", "metadata.json"]


# 6. Failed JSON replacement leaves a pair the loader ignores
def test_failed_json_replacement_is_ignored_by_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pkg = read_packaged_table()
    pkg_date = _packaged_as_of()
    cache_dir = universe_cache_dir()

    # Seed a valid cached table first
    day1 = pkg_date + timedelta(days=2)
    raw1 = _build_bist_csv(pkg.rows, day1)
    tbl1, _ = parse_source(raw1, previous=pkg, today=day1)
    write_table(cache_dir, tbl1)
    assert read_cached_table(today=day1) is not None

    # Now modify one row so CSV bytes change, and fail ONLY the metadata.json replace
    day2 = pkg_date + timedelta(days=5)
    out_sym = next(r.symbol for r in pkg.rows if r.xu100 and not r.xu050)
    rows2 = tuple(
        UniverseConstituent("TORN1", "TORN CORP", r.main_sector, r.sub_sector, False, False, True)
        if r.symbol == out_sym
        else r
        for r in pkg.rows
    )
    tbl2, _ = parse_source(_build_bist_csv(rows2, day2), previous=pkg, today=day2)

    real_replace = DiskBarCache._replace_file

    def _fail_json_replace(tmp: Path, dst: Path) -> None:
        if dst.name == "metadata.json":
            raise PermissionError("Simulated crash before JSON commit")
        real_replace(tmp, dst)

    monkeypatch.setattr(DiskBarCache, "_replace_file", staticmethod(_fail_json_replace))

    with pytest.raises(PermissionError):
        write_table(cache_dir, tbl2)

    # Temp files cleaned up; torn CSV + old JSON hash mismatch -> loader ignores cache
    assert not any(p.name.endswith(".tmp") for p in cache_dir.iterdir())
    assert read_cached_table(today=day2) is None
    assert load_active_table(today=day2).origin == "packaged"


# 7. Failure then immediate retry makes one network call; retry allowed after 24 hours
def test_auto_refresh_cooldown_and_manual_update_behavior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pkg = read_packaged_table()
    pkg_date = _packaged_as_of()
    due_day = pkg_date + timedelta(days=35)
    cache_dir = universe_cache_dir()

    fake_clock = [datetime(2027, 2, 1, 10, 0, tzinfo=timezone.utc)]
    monkeypatch.setattr(universe_updater, "_utc_now", lambda: fake_clock[0])

    calls = [0]
    mode = ["fail"]

    def _fake_urlopen(req: Any, timeout: float = 8.0) -> _FakeHTTPResponse:
        calls[0] += 1
        if mode[0] == "fail":
            raise urllib.error.URLError("Simulated network outage")
        payload = _build_bist_csv(pkg.rows, due_day)
        return _FakeHTTPResponse(payload)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    # First attempt fails and writes refresh_state.json
    res1 = auto_refresh_universe(today=due_day)
    assert res1.status == "failed"
    assert res1.error is not None
    assert calls[0] == 1
    assert (cache_dir / REFRESH_STATE_FILENAME).exists()

    # Immediate retry hits cooldown without making a second network call
    res2 = auto_refresh_universe(today=due_day)
    assert res2.status == "cooldown"
    assert calls[0] == 1

    # Advance 23h59m -> still in cooldown
    fake_clock[0] = fake_clock[0] + timedelta(hours=23, minutes=59)
    res3 = auto_refresh_universe(today=due_day)
    assert res3.status == "cooldown"
    assert calls[0] == 1

    # Advance past 24h -> retry is allowed and succeeds
    fake_clock[0] = fake_clock[0] + timedelta(minutes=2)
    mode[0] = "ok"
    res4 = auto_refresh_universe(today=due_day)
    assert res4.status in ("updated", "unchanged")
    assert calls[0] == 2
    assert read_cached_table(today=due_day) is not None

    # Now active table is fresh -> both auto_refresh and update_universe return "fresh"
    res5 = auto_refresh_universe(today=due_day)
    assert res5.status == "fresh"
    assert calls[0] == 2

    res6 = update_universe(today=due_day)
    assert res6.status == "fresh"
    assert calls[0] == 2

    # Corrupt or future refresh_state.json is ignored
    due_day2 = due_day + timedelta(days=35)
    (cache_dir / REFRESH_STATE_FILENAME).write_text("{corrupt", encoding="utf-8")
    res_corrupt = auto_refresh_universe(today=due_day2)
    assert res_corrupt.status in ("updated", "unchanged")
    assert calls[0] == 3

    due_day3 = due_day2 + timedelta(days=35)
    future_ts = (fake_clock[0] + timedelta(hours=5)).isoformat()
    (cache_dir / REFRESH_STATE_FILENAME).write_text(
        json.dumps({"last_attempt_at": future_ts}), encoding="utf-8"
    )
    res_future_state = auto_refresh_universe(today=due_day3)
    assert res_future_state.status in ("updated", "unchanged")
    assert calls[0] == 4

    # update_universe(force=True) ignores freshness & cooldown and rewrites local cache
    res_force = update_universe(force=True, today=due_day3)
    assert res_force.status in ("updated", "unchanged")
    assert calls[0] == 5


# 8. Cancellation is prompt and removes marker; unwritable cache makes no call; AssertionError propagates
def test_cancellation_removes_marker_and_unwritable_cache_is_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pkg_date = _packaged_as_of()
    due_day = pkg_date + timedelta(days=35)
    cache_dir = universe_cache_dir()

    # 8a. Blocked urlopen (conftest AssertionError) is NOT swallowed and removes marker
    with pytest.raises(AssertionError):
        auto_refresh_universe(today=due_day)
    assert not (cache_dir / REFRESH_STATE_FILENAME).exists()

    # 8b. Cancellation via fetch_hook interrupts promptly (< 1.5s) and removes marker
    release = threading.Event()

    def _slow_urlopen(req: Any, timeout: float = 8.0) -> _FakeHTTPResponse:
        release.wait(timeout=5.0)
        return _FakeHTTPResponse(b"")

    monkeypatch.setattr(urllib.request, "urlopen", _slow_urlopen)

    checks = [0]

    def _cancel_on_second_check(_detail: str) -> None:
        checks[0] += 1
        if checks[0] >= 2:
            raise ScanCancelledError("User cancelled scan")

    t0 = time.monotonic()
    try:
        with fetch_hook(_cancel_on_second_check):
            with pytest.raises(ScanCancelledError):
                auto_refresh_universe(today=due_day)
    finally:
        release.set()
    elapsed = time.monotonic() - t0
    assert elapsed < 1.5
    assert not (cache_dir / REFRESH_STATE_FILENAME).exists()

    # 8c. KeyboardInterrupt removes marker and re-raises
    def _kbd_urlopen(req: Any, timeout: float = 8.0) -> _FakeHTTPResponse:
        raise KeyboardInterrupt("Ctrl-C")

    monkeypatch.setattr(urllib.request, "urlopen", _kbd_urlopen)
    with pytest.raises(KeyboardInterrupt):
        auto_refresh_universe(today=due_day)
    assert not (cache_dir / REFRESH_STATE_FILENAME).exists()

    # 8d. Unwritable cache directory returns disabled without calling urlopen
    blocker_file = tmp_path / "not_a_directory"
    blocker_file.write_text("file blocking mkdir", encoding="utf-8")
    monkeypatch.setenv(UNIVERSE_DIR_ENV, str(blocker_file))

    called = [False]

    def _must_not_call(*args: Any, **kwargs: Any) -> Any:
        called[0] = True
        raise AssertionError("Network must not be called when cache is unwritable")

    monkeypatch.setattr(urllib.request, "urlopen", _must_not_call)
    res_disabled = auto_refresh_universe(today=due_day)
    assert res_disabled.status == "disabled"
    assert called[0] is False


# 9. Hung download stops at the deadline
def test_hung_download_stops_at_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()

    def _hung_urlopen(req: Any, timeout: float = 8.0) -> _FakeHTTPResponse:
        release.wait(timeout=5.0)
        return _FakeHTTPResponse(b"late")

    monkeypatch.setattr(urllib.request, "urlopen", _hung_urlopen)

    t0 = time.monotonic()
    try:
        with pytest.raises(UniverseUpdateError, match="timed out"):
            download_source(deadline_s=0.4)
    finally:
        release.set()

    elapsed = time.monotonic() - t0
    assert elapsed < 1.5


# 10. Script wrapper: date-only change leaves files byte-identical; membership change writes files & summary
def test_script_wrapper_date_only_and_membership_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script_mod = _load_script_module()
    pkg = read_packaged_table()
    prev_day, next_day = _same_quarter_pair(date.today())

    # Seed tmp data_dir with a packaged table dated prev_day (same quarter as next_day)
    q = (prev_day.month - 1) // 3 + 1
    seed_meta = dict(pkg.meta)
    seed_meta["as_of"] = prev_day.isoformat()
    seed_meta["period"] = f"{prev_day.year}-Q{q}"
    seed_tbl = UniverseTable(rows=pkg.rows, meta=seed_meta, origin="packaged")

    data_dir = tmp_path / "data"
    write_table(data_dir, seed_tbl)
    orig_csv = (data_dir / "bist_indices.csv").read_bytes()
    orig_meta = (data_dir / "metadata.json").read_bytes()

    # 10a. Date-only change leaves packaged files byte-identical
    raw_date_only = _build_bist_csv(pkg.rows, next_day)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=8.0: _FakeHTTPResponse(raw_date_only),
    )

    rc = script_mod.main([], data_dir=data_dir)
    assert rc == 0
    assert (data_dir / "bist_indices.csv").read_bytes() == orig_csv
    assert (data_dir / "metadata.json").read_bytes() == orig_meta
    assert "No packaged BIST universe changes" in capsys.readouterr().out

    # 10b. --force writes even on date-only change
    rc_force = script_mod.main(["--force"], data_dir=data_dir)
    assert rc_force == 0
    forced_meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    assert forced_meta["as_of"] == next_day.isoformat()
    _ = capsys.readouterr()

    # Reset to seed_tbl for membership change test
    write_table(data_dir, seed_tbl)
    out_sym = next(r.symbol for r in pkg.rows if r.xu100 and not r.xu050)
    swapped = tuple(
        UniverseConstituent("NEW99", "EXTERNAL CORP NAME", r.main_sector, r.sub_sector, False, False, True)
        if r.symbol == out_sym
        else r
        for r in pkg.rows
    )
    raw_swap = _build_bist_csv(swapped, next_day)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=8.0: _FakeHTTPResponse(raw_swap),
    )

    summary_path = tmp_path / "summary" / "universe.md"
    rc_swap = script_mod.main(["--summary", str(summary_path)], data_dir=data_dir)
    assert rc_swap == 0

    new_csv_bytes = (data_dir / "bist_indices.csv").read_bytes()
    new_meta_bytes = (data_dir / "metadata.json").read_bytes()
    assert b"\r" not in new_csv_bytes
    assert b"\r" not in new_meta_bytes
    assert b"NEW99" in new_csv_bytes

    summary_text = summary_path.read_text(encoding="utf-8")
    assert "| Index | Added | Removed | Count |" in summary_text
    assert "NEW99" in summary_text
    assert out_sym in summary_text
    assert "EXTERNAL CORP NAME" not in summary_text

    # 10c. Failure returns exit code 1
    def _fail_open(req: Any, timeout: float = 8.0) -> _FakeHTTPResponse:
        raise urllib.error.URLError("down")

    monkeypatch.setattr(urllib.request, "urlopen", _fail_open)
    rc_fail = script_mod.main([], data_dir=data_dir)
    assert rc_fail == 1
    assert "ERROR:" in capsys.readouterr().err

    # Also test direct update_packaged helper returns unchanged when no diff
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=8.0: _FakeHTTPResponse(raw_swap),
    )
    res_unchanged = update_packaged(data_dir)
    assert res_unchanged.status == "unchanged"
    assert isinstance(universe_loader.universe_cache_dir(), Path)


# 11. csv.Error payloads (>131 KB single-line HTML / NUL bytes) raise UniverseUpdateError & preserve cooldown
def test_csv_error_payloads_handled_cleanly_and_keep_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib

    pkg = read_packaged_table()
    pkg_date = _packaged_as_of()
    due_day = pkg_date + timedelta(days=35)
    cache_dir = universe_cache_dir()

    huge_single_line_html = b"<html>" + b"x" * 200_000 + b"</html>"
    nul_payload = (
        b"PAY KODU;PAY ADI;ENDEKS KODU;TR;EN;TARIH\n"
        b"THYAO;\x00CORRUPT;XU100;TR;EN;" + due_day.strftime("%d/%m/%Y").encode("ascii") + b"\n"
    )

    for payload in (huge_single_line_html, nul_payload):
        with pytest.raises(UniverseUpdateError, match="Malformed CSV"):
            parse_source(payload, previous=pkg, today=due_day)

        state_file = cache_dir / REFRESH_STATE_FILENAME
        state_file.unlink(missing_ok=True)
        calls = [0]

        def _serve_bad(
            req: Any,
            timeout: float = 8.0,
            body: bytes = payload,
            counter: list[int] = calls,
        ) -> _FakeHTTPResponse:
            counter[0] += 1
            return _FakeHTTPResponse(body)

        monkeypatch.setattr(urllib.request, "urlopen", _serve_bad)
        res = auto_refresh_universe(today=due_day)
        assert res.status == "failed"
        assert res.error is not None
        assert state_file.exists()

        # Cooldown marker kept intact -> immediate retry does not call network
        res_again = auto_refresh_universe(today=due_day)
        assert res_again.status == "cooldown"
        assert calls[0] == 1

    # Defensive check: cached CSV with NUL byte & matching sha256 falls back to packaged cleanly
    write_table(cache_dir, pkg)
    corrupt_csv = b"symbol,name,main_sector,sub_sector,xu030,xu050,xu100\nTHYAO,\x00BAD,XUHIZ,XULAS,1,1,1\n"
    (cache_dir / "bist_indices.csv").write_bytes(corrupt_csv)
    meta_path = cache_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["as_of"] = due_day.isoformat()
    meta["csv_sha256"] = hashlib.sha256(corrupt_csv).hexdigest()
    meta_path.write_text(json.dumps(meta) + "\n", encoding="utf-8")
    assert read_cached_table(today=due_day) is None
    assert load_active_table(today=due_day).origin == "packaged"
