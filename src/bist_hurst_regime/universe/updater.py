"""Official Borsa Istanbul constituent downloader, parser, differ, and atomic writer."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import re
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from ..data.cache import DiskBarCache
from ..data.fetch_control import checkpoint
from .loader import (
    BENCHMARK_SYMBOL,
    MAX_FUTURE_DAYS,
    SUPPORTED_INDICES,
    TABLE_SCHEMA,
    UniverseConstituent,
    UniverseTable,
    _parse_csv_rows,
    _parse_iso_date,
    load_active_table,
    needs_universe_refresh,
    universe_cache_dir,
    validate_rows,
)

logger = logging.getLogger("bist_hurst_regime.universe.updater")

BORSA_ISTANBUL_URL = "https://www.borsaistanbul.com/datum/hisse_endeks_ds.csv"
MAX_DOWNLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
COOLDOWN_HOURS = 24
REFRESH_STATE_FILENAME = "refresh_state.json"

MAIN_SECTORS: tuple[str, ...] = ("XUSIN", "XUMAL", "XUHIZ", "XUTEK")
SUB_SECTORS: tuple[str, ...] = (
    "XBANK",
    "XHOLD",
    "XSGRT",
    "XGMYO",
    "XFINK",
    "XAKUR",
    "XGSYO",
    "XYORT",
    "XELKT",
    "XULAS",
    "XILTM",
    "XTCRT",
    "XTRZM",
    "XSPOR",
    "XINSA",
    "XBLSM",
    "XGIDA",
    "XKMYA",
    "XMANA",
    "XMESY",
    "XTAST",
    "XTEKS",
    "XKAGT",
    "XMADN",
)

_CSV_FIELDNAMES = ("symbol", "name", "main_sector", "sub_sector", "xu030", "xu050", "xu100")
_DATE_DDMMYYYY_RE = re.compile(r"^\d{2}/\d{2}/\d{4}$")
_SYMBOL_RE = re.compile(r"^[A-Z0-9]{2,6}$")
_EXPECTED_COUNTS: dict[str, int] = {"XU100": 100, "XU050": 50, "XU030": 30}


class UniverseUpdateError(RuntimeError):
    """Raised when downloading, parsing, or validating Borsa Istanbul constituents fails."""


@dataclass(frozen=True)
class IndexDiff:
    """Added and removed symbols for a single BIST index."""

    added: tuple[str, ...]
    removed: tuple[str, ...]


@dataclass(frozen=True)
class UniverseDiff:
    """Structured difference between two official BIST constituent tables."""

    indices: dict[str, IndexDiff]
    sector_changes: tuple[tuple[str, str, str], ...]
    name_changes: tuple[str, ...]
    period_change: tuple[str, str] | None

    @property
    def has_membership_changes(self) -> bool:
        return any(d.added or d.removed for d in self.indices.values())

    @property
    def has_changes(self) -> bool:
        return (
            self.has_membership_changes
            or bool(self.sector_changes)
            or bool(self.name_changes)
            or self.period_change is not None
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "has_changes": self.has_changes,
            "has_membership_changes": self.has_membership_changes,
            "indices": {
                idx: {"added": list(d.added), "removed": list(d.removed)}
                for idx, d in self.indices.items()
            },
            "sector_changes": [
                {"symbol": sym, "old": old_s, "new": new_s}
                for sym, old_s, new_s in self.sector_changes
            ],
            "name_changes": list(self.name_changes),
            "period_change": list(self.period_change) if self.period_change is not None else None,
        }

    def to_markdown(self) -> str:
        """Render an English Markdown summary using only validated tickers and sector codes."""
        lines: list[str] = [
            "## BIST Index Constituents Update",
            "",
            "| Index | Added | Removed | Count |",
            "| --- | --- | --- | --- |",
        ]
        for idx in SUPPORTED_INDICES:
            idx_diff = self.indices.get(idx, IndexDiff(added=(), removed=()))
            added_str = ", ".join(idx_diff.added) if idx_diff.added else "-"
            removed_str = ", ".join(idx_diff.removed) if idx_diff.removed else "-"
            count = _EXPECTED_COUNTS.get(idx, 0)
            lines.append(f"| {idx} | {added_str} | {removed_str} | {count} |")

        if self.period_change is not None:
            old_p, new_p = self.period_change
            lines.extend(["", f"Period: `{old_p}` -> `{new_p}`"])

        if self.sector_changes:
            lines.extend(["", "### Sector changes", ""])
            for sym, old_s, new_s in self.sector_changes:
                lines.append(f"- `{sym}`: `{old_s or 'NONE'}` -> `{new_s or 'NONE'}`")

        if self.name_changes:
            lines.extend(["", "### Name changes", "", f"- {', '.join(f'`{s}`' for s in self.name_changes)}"])

        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class UpdateResult:
    """Outcome of a universe refresh or packaged-data update operation."""

    status: Literal["updated", "unchanged", "fresh", "cooldown", "disabled", "failed"]
    table: UniverseTable
    diff: UniverseDiff | None = None
    notices: tuple[str, ...] = ()
    error: str | None = None


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _format_sector(main_sector: str, sub_sector: str) -> str:
    if main_sector and sub_sector:
        return f"{main_sector}/{sub_sector}"
    if main_sector:
        return main_sector
    if sub_sector:
        return f"/{sub_sector}"
    return ""


def _parse_ddmmyyyy(raw: str) -> date | None:
    text = raw.strip()
    if not _DATE_DDMMYYYY_RE.match(text):
        return None
    try:
        return datetime.strptime(text, "%d/%m/%Y").date()
    except ValueError:
        return None


def download_source(url: str = BORSA_ISTANBUL_URL, *, deadline_s: float = 8.0) -> bytes:
    """Download the official Borsa Istanbul constituent CSV with a hard wall-clock deadline.

    Runs the blocking ``urllib.request.urlopen`` call in a daemon thread that returns
    raw bytes only, while the caller polls every 0.25 s and invokes
    ``fetch_control.checkpoint()``. Never swallows ``AssertionError``,
    ``KeyboardInterrupt``, or scan cancellation exceptions.
    """
    checkpoint("universe:download")
    if deadline_s <= 0.0:
        raise UniverseUpdateError("Download deadline must be positive")

    done = threading.Event()
    result_box: list[bytes] = []
    error_box: list[BaseException] = []

    def _worker() -> None:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "bist-hurst-regime/0.1"},
            )
            socket_timeout = max(0.5, min(float(deadline_s), 8.0))
            with urllib.request.urlopen(req, timeout=socket_timeout) as resp:
                chunks: list[bytes] = []
                total = 0
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise UniverseUpdateError(
                            f"Universe source exceeds maximum allowed size ({MAX_DOWNLOAD_BYTES} bytes)"
                        )
                    chunks.append(chunk)
                result_box.append(b"".join(chunks))
        except BaseException as exc:
            error_box.append(exc)
        finally:
            done.set()

    thread = threading.Thread(target=_worker, name="bhr-universe-download", daemon=True)
    thread.start()

    poll_s = 0.25
    deadline = time.monotonic() + float(deadline_s)
    while not done.is_set():
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise UniverseUpdateError(
                f"Universe download timed out after {deadline_s:.1f}s"
            )
        done.wait(timeout=min(poll_s, remaining))
        checkpoint("universe:download")

    if error_box:
        exc = error_box[0]
        if isinstance(exc, (AssertionError, KeyboardInterrupt, SystemExit, UniverseUpdateError)):
            raise exc
        raise UniverseUpdateError(f"Failed to download universe source: {exc}") from exc

    if not result_box:
        raise UniverseUpdateError("Universe download returned no data")
    return result_box[0]


def parse_source(
    raw: bytes,
    *,
    previous: UniverseTable | None,
    today: date,
    url: str = BORSA_ISTANBUL_URL,
) -> tuple[UniverseTable, tuple[str, ...]]:
    """Parse and validate a raw Borsa Istanbul ``hisse_endeks_ds.csv`` payload."""
    if len(raw) > MAX_DOWNLOAD_BYTES:
        raise UniverseUpdateError(
            f"Universe source exceeds maximum allowed size ({MAX_DOWNLOAD_BYTES} bytes)"
        )

    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UniverseUpdateError(f"Universe source is not valid UTF-8: {exc}") from exc
    if "\x00" in text:
        raise UniverseUpdateError("Malformed CSV payload: unexpected NUL byte")

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=";")

    started = False
    xu100_names: dict[str, str] = {}
    xu050_set: set[str] = set()
    xu030_set: set[str] = set()
    sym_indices: dict[str, set[str]] = {}
    index_dates: set[date] = set()

    try:
        for line_no, row in enumerate(reader, start=1):
            if not row or all(not cell.strip() for cell in row):
                continue

            if not started:
                if len(row) != 6:
                    continue
                first_date = _parse_ddmmyyyy(row[5])
                if first_date is None:
                    continue
                started = True
                row_date = first_date
            else:
                if len(row) != 6:
                    raise UniverseUpdateError(
                        f"Malformed row at line {line_no}: expected 6 columns, got {len(row)}"
                    )
                parsed_date = _parse_ddmmyyyy(row[5])
                if parsed_date is None:
                    raise UniverseUpdateError(
                        f"Invalid date {row[5]!r} at line {line_no}: expected DD/MM/YYYY"
                    )
                row_date = parsed_date

            raw_code = row[0].strip()
            sym = raw_code.split(".")[0].strip().upper()
            name = row[1].strip()
            idx_code = row[2].strip().upper()

            if idx_code in SUPPORTED_INDICES:
                if not _SYMBOL_RE.match(sym):
                    raise UniverseUpdateError(
                        f"Invalid ticker symbol {raw_code!r} at line {line_no}"
                    )
                index_dates.add(row_date)
                if idx_code == "XU100":
                    if sym not in xu100_names or not xu100_names[sym]:
                        xu100_names[sym] = name
                elif idx_code == "XU050":
                    xu050_set.add(sym)
                elif idx_code == "XU030":
                    xu030_set.add(sym)

            if sym and idx_code:
                sym_indices.setdefault(sym, set()).add(idx_code)
    except csv.Error as exc:
        raise UniverseUpdateError(f"Malformed CSV payload: {exc}") from exc

    if not started:
        raise UniverseUpdateError("No valid data rows found in Borsa Istanbul constituent CSV")
    if not index_dates:
        raise UniverseUpdateError("No XU100/XU050/XU030 rows found in Borsa Istanbul CSV")
    if len(index_dates) != 1:
        dates_str = ", ".join(sorted(d.isoformat() for d in index_dates))
        raise UniverseUpdateError(
            f"Expected a single effective date across XU100/XU050/XU030, found: {dates_str}"
        )

    as_of_date = next(iter(index_dates))
    if as_of_date > today + timedelta(days=MAX_FUTURE_DAYS):
        raise UniverseUpdateError(
            f"Source date {as_of_date.isoformat()} is more than {MAX_FUTURE_DAYS} days ahead of {today.isoformat()}"
        )

    if previous is not None:
        prev_date = _parse_iso_date(previous.meta.get("as_of"))
        if prev_date is not None and as_of_date < prev_date:
            raise UniverseUpdateError(
                f"Source date {as_of_date.isoformat()} is older than active table {prev_date.isoformat()}"
            )

    xu100_set = set(xu100_names.keys())
    if len(xu100_set) != 100:
        raise UniverseUpdateError(f"Expected 100 XU100 constituents, got {len(xu100_set)}")
    if len(xu050_set) != 50:
        raise UniverseUpdateError(f"Expected 50 XU050 constituents, got {len(xu050_set)}")
    if len(xu030_set) != 30:
        raise UniverseUpdateError(f"Expected 30 XU030 constituents, got {len(xu030_set)}")
    if not xu030_set.issubset(xu050_set):
        raise UniverseUpdateError(
            f"XU030 is not a subset of XU050: diff={sorted(xu030_set - xu050_set)}"
        )
    if not xu050_set.issubset(xu100_set):
        raise UniverseUpdateError(
            f"XU050 is not a subset of XU100: diff={sorted(xu050_set - xu100_set)}"
        )

    prev_by_sym: dict[str, UniverseConstituent] = (
        {r.symbol: r for r in previous.rows} if previous is not None else {}
    )
    notices: list[str] = []
    rows_list: list[UniverseConstituent] = []

    for sym in sorted(xu100_set):
        indices = sym_indices.get(sym, set())
        main_sec = next((s for s in MAIN_SECTORS if s in indices), "")
        sub_sec = next((s for s in SUB_SECTORS if s in indices), "")

        prev_c = prev_by_sym.get(sym)
        if not main_sec and prev_c is not None and prev_c.main_sector:
            main_sec = prev_c.main_sector
            notices.append(
                f"sector_fallback:{sym}: main_sector not matched in source, kept previous '{main_sec}'"
            )
        if not sub_sec and prev_c is not None and prev_c.sub_sector:
            sub_sec = prev_c.sub_sector
            notices.append(
                f"sector_fallback:{sym}: sub_sector not matched in source, kept previous '{sub_sec}'"
            )

        rows_list.append(
            UniverseConstituent(
                symbol=sym,
                name=xu100_names[sym],
                main_sector=main_sec,
                sub_sector=sub_sec,
                xu030=sym in xu030_set,
                xu050=sym in xu050_set,
                xu100=True,
            )
        )

    rows = tuple(rows_list)
    row_errors = validate_rows(rows)
    if row_errors:
        raise UniverseUpdateError("; ".join(row_errors))

    as_of_iso = as_of_date.isoformat()
    quarter = (as_of_date.month - 1) // 3 + 1
    period = f"{as_of_date.year}-Q{quarter}"
    meta: dict[str, object] = {
        "schema": TABLE_SCHEMA,
        "as_of": as_of_iso,
        "period": period,
        "source": "Borsa Istanbul official equity index constituents",
        "source_url": url,
        "benchmark": BENCHMARK_SYMBOL,
        "counts": {
            "XU100": len(xu100_set),
            "XU050": len(xu050_set),
            "XU030": len(xu030_set),
        },
    }
    return UniverseTable(rows=rows, meta=meta, origin="cached"), tuple(notices)


def compute_diff(old: UniverseTable, new: UniverseTable) -> UniverseDiff:
    """Compute membership, sector, name, and period differences between two tables."""
    old_map = {r.symbol: r for r in old.rows}
    new_map = {r.symbol: r for r in new.rows}

    indices: dict[str, IndexDiff] = {}
    for idx in SUPPORTED_INDICES:
        col = idx.lower()
        old_set = {r.symbol for r in old.rows if getattr(r, col)}
        new_set = {r.symbol for r in new.rows if getattr(r, col)}
        indices[idx] = IndexDiff(
            added=tuple(sorted(new_set - old_set)),
            removed=tuple(sorted(old_set - new_set)),
        )

    sector_changes: list[tuple[str, str, str]] = []
    name_changes: list[str] = []
    for sym in sorted(set(old_map) & set(new_map)):
        o = old_map[sym]
        n = new_map[sym]
        old_sec = _format_sector(o.main_sector, o.sub_sector)
        new_sec = _format_sector(n.main_sector, n.sub_sector)
        if old_sec != new_sec:
            sector_changes.append((sym, old_sec, new_sec))
        if o.name != n.name:
            name_changes.append(sym)

    old_period = str(old.meta.get("period", ""))
    new_period = str(new.meta.get("period", ""))
    period_change = (old_period, new_period) if old_period != new_period else None

    return UniverseDiff(
        indices=indices,
        sector_changes=tuple(sector_changes),
        name_changes=tuple(name_changes),
        period_change=period_change,
    )


def write_table(directory: Path, table: UniverseTable) -> None:
    """Atomically write LF-only ``bist_indices.csv`` and ``metadata.json`` into ``directory``.

    Replaces the CSV first and ``metadata.json`` (containing ``schema`` and ``csv_sha256``)
    last as the commit marker, retrying Windows ``PermissionError`` via
    ``DiskBarCache._replace_file`` and cleaning up any temp files in ``finally``.
    """
    directory.mkdir(parents=True, exist_ok=True)

    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=_CSV_FIELDNAMES, lineterminator="\n")
    writer.writeheader()
    for c in table.rows:
        writer.writerow(
            {
                "symbol": c.symbol,
                "name": c.name,
                "main_sector": c.main_sector,
                "sub_sector": c.sub_sector,
                "xu030": "1" if c.xu030 else "0",
                "xu050": "1" if c.xu050 else "0",
                "xu100": "1" if c.xu100 else "0",
            }
        )
    csv_bytes = buf.getvalue().encode("utf-8")
    csv_sha256 = hashlib.sha256(csv_bytes).hexdigest()

    meta_payload: dict[str, object] = dict(table.meta)
    meta_payload["schema"] = TABLE_SCHEMA
    meta_payload["csv_sha256"] = csv_sha256
    json_bytes = (json.dumps(meta_payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

    token = f"{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    csv_path = directory / "bist_indices.csv"
    meta_path = directory / "metadata.json"
    tmp_csv = directory / f".bist_indices.csv.{token}"
    tmp_meta = directory / f".metadata.json.{token}"

    try:
        tmp_csv.write_bytes(csv_bytes)
        tmp_meta.write_bytes(json_bytes)
        DiskBarCache._replace_file(tmp_csv, csv_path)
        DiskBarCache._replace_file(tmp_meta, meta_path)
    finally:
        for tmp in (tmp_csv, tmp_meta):
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def _is_in_cooldown(cache_dir: Path, now_utc: datetime) -> bool:
    state_path = cache_dir / REFRESH_STATE_FILENAME
    if not state_path.exists():
        return False
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return False
        ts_raw = raw.get("last_attempt_at")
        if not isinstance(ts_raw, str) or not ts_raw.strip():
            return False
        last_attempt = datetime.fromisoformat(ts_raw.strip())
        if last_attempt.tzinfo is None:
            last_attempt = last_attempt.replace(tzinfo=timezone.utc)
        else:
            last_attempt = last_attempt.astimezone(timezone.utc)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False

    if last_attempt > now_utc:
        return False
    return (now_utc - last_attempt) < timedelta(hours=COOLDOWN_HOURS)


def _write_refresh_state(cache_dir: Path, attempted_at: datetime) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    state_path = cache_dir / REFRESH_STATE_FILENAME
    token = f"{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp_state = cache_dir / f".{REFRESH_STATE_FILENAME}.{token}"
    payload = json.dumps(
        {"last_attempt_at": attempted_at.astimezone(timezone.utc).isoformat()},
        indent=2,
    ) + "\n"
    try:
        tmp_state.write_bytes(payload.encode("utf-8"))
        DiskBarCache._replace_file(tmp_state, state_path)
    finally:
        try:
            tmp_state.unlink(missing_ok=True)
        except OSError:
            pass


def _delete_refresh_state(cache_dir: Path) -> None:
    try:
        DiskBarCache._unlink_file(cache_dir / REFRESH_STATE_FILENAME)
    except OSError:
        pass


def update_universe(*, force: bool = False, today: date | None = None) -> UpdateResult:
    """Refresh the user-local BIST universe cache from Borsa Istanbul.

    Returns ``status="fresh"`` without downloading when not due (unless ``force=True``).
    Ignores the 24-hour auto-refresh cooldown and raises on failure.
    """
    ref_day = today or date.today()
    active = load_active_table(today=ref_day)
    if not force and not needs_universe_refresh(active.meta, ref_day):
        return UpdateResult(status="fresh", table=active)

    raw = download_source()
    new_table, notices = parse_source(raw, previous=active, today=ref_day)
    diff = compute_diff(active, new_table)

    cache_dir = universe_cache_dir()
    write_table(cache_dir, new_table)
    _delete_refresh_state(cache_dir)

    return UpdateResult(
        status="updated" if diff.has_changes else "unchanged",
        table=new_table,
        diff=diff,
        notices=notices,
    )


def auto_refresh_universe(*, today: date | None = None) -> UpdateResult:
    """Automatically refresh the local BIST universe when due, with 24-hour cooldown.

    Returns ``status="disabled"`` without touching the network if the cache directory
    cannot be written, and returns ``status="failed"`` instead of raising
    ``UniverseUpdateError`` or ``OSError``. Cancellation (e.g. ``ScanCancelledError``),
    ``KeyboardInterrupt``, and ``AssertionError`` delete the cooldown marker and re-raise.
    """
    ref_day = today or date.today()
    active = load_active_table(today=ref_day)
    if not needs_universe_refresh(active.meta, ref_day):
        return UpdateResult(status="fresh", table=active)

    cache_dir = universe_cache_dir()
    now_utc = _utc_now()
    if _is_in_cooldown(cache_dir, now_utc):
        return UpdateResult(status="cooldown", table=active)

    try:
        _write_refresh_state(cache_dir, now_utc)
    except OSError as exc:
        logger.warning(
            "Universe cache directory %s is not writable (%s); skipping automatic refresh",
            cache_dir,
            exc,
        )
        return UpdateResult(status="disabled", table=active, error=str(exc))

    try:
        raw = download_source()
        new_table, notices = parse_source(raw, previous=active, today=ref_day)
        diff = compute_diff(active, new_table)
        write_table(cache_dir, new_table)
        return UpdateResult(
            status="updated" if diff.has_changes else "unchanged",
            table=new_table,
            diff=diff,
            notices=notices,
        )
    except (UniverseUpdateError, OSError) as exc:
        logger.warning("Automatic universe refresh failed: %s", exc)
        return UpdateResult(status="failed", table=active, error=str(exc))
    except BaseException:
        _delete_refresh_state(cache_dir)
        raise


def _read_table_from_dir(data_dir: Path) -> UniverseTable | None:
    csv_path = data_dir / "bist_indices.csv"
    meta_path = data_dir / "metadata.json"
    if not csv_path.exists() or not meta_path.exists():
        return None
    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(raw_meta, dict):
        return None
    rows = _parse_csv_rows(csv_path.read_text(encoding="utf-8"))
    return UniverseTable(rows=rows, meta=dict(raw_meta), origin="packaged")


def update_packaged(data_dir: Path, *, force: bool = False) -> UpdateResult:
    """Download Borsa Istanbul constituents and update packaged ``data_dir`` on real changes.

    Always downloads. Writes files only if ``diff.has_changes`` is true, ``force=True``,
    or ``data_dir`` does not yet contain a packaged table. Date-only changes leave
    packaged files byte-identical.
    """
    prev = _read_table_from_dir(data_dir)
    ref_day = date.today()
    raw = download_source()
    parsed, notices = parse_source(raw, previous=prev, today=ref_day)
    new_table = UniverseTable(rows=parsed.rows, meta=parsed.meta, origin="packaged")

    diff = compute_diff(prev, new_table) if prev is not None else None
    should_write = force or prev is None or (diff is not None and diff.has_changes)
    if should_write:
        write_table(data_dir, new_table)
        return UpdateResult(
            status="updated",
            table=new_table,
            diff=diff,
            notices=notices,
        )

    assert prev is not None
    return UpdateResult(
        status="unchanged",
        table=prev,
        diff=diff,
        notices=notices,
    )
