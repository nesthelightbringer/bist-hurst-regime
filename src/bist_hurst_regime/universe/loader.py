"""Official BIST index constituent loader (XU100, XU050, XU030, or custom file).

This module is strictly offline by construction and must never import ``updater``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from importlib import resources
from pathlib import Path

from platformdirs import user_cache_dir

from ..data.provider import normalize_bist_symbol

logger = logging.getLogger("bist_hurst_regime.universe")

BENCHMARK_SYMBOL = "XU100"
STALE_DAYS_WARNING = 100
SUPPORTED_INDICES = ("XU100", "XU050", "XU030")

UNIVERSE_DIR_ENV = "BIST_HURST_UNIVERSE_DIR"
TABLE_SCHEMA = 1
REFRESH_INTERVAL_DAYS = 30
MAX_FUTURE_DAYS = 21

_ALIAS_MAP: dict[str, str] = {
    "BIST100": "XU100",
    "BIST50": "XU050",
    "BIST30": "XU030",
    "XU100": "XU100",
    "XU050": "XU050",
    "XU030": "XU030",
}

_REQUIRED_CSV_COLUMNS = frozenset(
    {"symbol", "name", "main_sector", "sub_sector", "xu030", "xu050", "xu100"}
)


@dataclass(frozen=True)
class UniverseConstituent:
    """Single official BIST index constituent."""

    symbol: str
    name: str
    main_sector: str
    sub_sector: str
    xu030: bool
    xu050: bool
    xu100: bool


@dataclass(frozen=True)
class Universe:
    """Loaded equity universe with provenance metadata."""

    name: str
    symbols: tuple[str, ...]
    constituents: tuple[UniverseConstituent, ...]
    as_of: str
    period: str
    source_url: str
    benchmark: str = BENCHMARK_SYMBOL
    stale_warning: str | None = None
    source_origin: str = "packaged"


@dataclass(frozen=True)
class UniverseTable:
    """Complete official constituent table with metadata and origin."""

    rows: tuple[UniverseConstituent, ...]
    meta: dict[str, object]
    origin: str


def universe_cache_dir() -> Path:
    """Return the user-local directory for refreshed BIST universe files.

    Reads ``BIST_HURST_UNIVERSE_DIR`` at call time if set and non-empty.
    """
    env_dir = os.environ.get(UNIVERSE_DIR_ENV, "").strip()
    if env_dir:
        return Path(env_dir)
    return Path(user_cache_dir("bist-hurst-regime")) / "universe"


def is_official_index(name: str | Path) -> bool:
    """Return ``True`` if ``name`` refers to an official BIST index or alias."""
    return str(name).strip().upper() in _ALIAS_MAP


def _parse_iso_date(value: object) -> date | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError:
        return None


def _year_quarter(day: date) -> tuple[int, int]:
    return (day.year, (day.month - 1) // 3 + 1)


def _parse_csv_rows(csv_text: str) -> tuple[UniverseConstituent, ...]:
    if "\x00" in csv_text:
        raise ValueError("Universe CSV contains unexpected NUL byte")
    reader = csv.DictReader(csv_text.splitlines())
    if reader.fieldnames is None or not _REQUIRED_CSV_COLUMNS.issubset(set(reader.fieldnames)):
        raise ValueError(f"Universe CSV missing required columns: {reader.fieldnames!r}")

    rows: list[UniverseConstituent] = []
    for row in reader:
        raw_sym = row.get("symbol")
        if not isinstance(raw_sym, str) or not raw_sym.strip():
            raise ValueError("Universe CSV contains a row with an empty symbol")
        rows.append(
            UniverseConstituent(
                symbol=normalize_bist_symbol(raw_sym),
                name=(row.get("name") or "").strip(),
                main_sector=(row.get("main_sector") or "").strip().upper(),
                sub_sector=(row.get("sub_sector") or "").strip().upper(),
                xu030=(row.get("xu030") or "0").strip() == "1",
                xu050=(row.get("xu050") or "0").strip() == "1",
                xu100=(row.get("xu100") or "0").strip() == "1",
            )
        )
    return tuple(rows)


def validate_rows(rows: Sequence[UniverseConstituent]) -> list[str]:
    """Validate XU100/XU050/XU030 counts, uniqueness, and subset invariants."""
    errors: list[str] = []

    all_symbols = [r.symbol for r in rows]
    if any(not s for s in all_symbols):
        errors.append("Universe contains an empty symbol")
    if len(all_symbols) != len(set(all_symbols)):
        errors.append(
            f"Universe contains duplicate symbols ({len(all_symbols)} rows, {len(set(all_symbols))} unique)"
        )

    u100 = [r.symbol for r in rows if r.xu100]
    u50 = [r.symbol for r in rows if r.xu050]
    u30 = [r.symbol for r in rows if r.xu030]

    s100 = set(u100)
    s50 = set(u50)
    s30 = set(u30)

    if len(u100) != 100 or len(s100) != 100:
        errors.append(f"XU100 must have 100 unique symbols, got {len(u100)} ({len(s100)} unique)")
    if len(u50) != 50 or len(s50) != 50:
        errors.append(f"XU050 must have 50 unique symbols, got {len(u50)} ({len(s50)} unique)")
    if len(u30) != 30 or len(s30) != 30:
        errors.append(f"XU030 must have 30 unique symbols, got {len(u30)} ({len(s30)} unique)")
    if not s30.issubset(s50):
        errors.append(f"XU030 is not a subset of XU050: diff={sorted(s30 - s50)}")
    if not s50.issubset(s100):
        errors.append(f"XU050 is not a subset of XU100: diff={sorted(s50 - s100)}")
    return errors


def read_packaged_table() -> UniverseTable:
    """Read the official constituent table bundled inside the installed package."""
    data_pkg = resources.files("bist_hurst_regime.universe").joinpath("data")
    csv_text = data_pkg.joinpath("bist_indices.csv").read_text(encoding="utf-8")
    raw_meta = json.loads(data_pkg.joinpath("metadata.json").read_text(encoding="utf-8"))
    if not isinstance(raw_meta, dict):
        raise ValueError("Packaged universe metadata.json must be a JSON object")
    meta: dict[str, object] = dict(raw_meta)
    rows = _parse_csv_rows(csv_text)
    return UniverseTable(rows=rows, meta=meta, origin="packaged")


def read_cached_table(*, today: date | None = None) -> UniverseTable | None:
    """Read and validate the user-local cached universe table.

    Returns ``None`` (logging a warning on corrupt/invalid data, never raising)
    if the cached files are absent, mismatched, invalid, or implausibly future-dated.
    """
    cache_dir = universe_cache_dir()
    csv_path = cache_dir / "bist_indices.csv"
    meta_path = cache_dir / "metadata.json"

    csv_exists = csv_path.exists()
    meta_exists = meta_path.exists()
    if not csv_exists and not meta_exists:
        return None
    if not csv_exists or not meta_exists:
        logger.warning(
            "Ignoring incomplete cached universe in %s (csv=%s, meta=%s)",
            cache_dir,
            csv_exists,
            meta_exists,
        )
        return None

    try:
        csv_bytes = csv_path.read_bytes()
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(raw_meta, dict):
            logger.warning("Ignoring cached universe in %s: metadata.json is not an object", cache_dir)
            return None
        meta: dict[str, object] = dict(raw_meta)

        schema_val = meta.get("schema")
        if type(schema_val) is not int or schema_val != TABLE_SCHEMA:
            logger.warning(
                "Ignoring cached universe in %s: unsupported schema=%r (expected %d)",
                cache_dir,
                schema_val,
                TABLE_SCHEMA,
            )
            return None

        expected_sha = meta.get("csv_sha256")
        actual_sha = hashlib.sha256(csv_bytes).hexdigest()
        if not isinstance(expected_sha, str) or actual_sha != expected_sha:
            logger.warning(
                "Ignoring cached universe in %s: csv_sha256 mismatch",
                cache_dir,
            )
            return None

        as_of_date = _parse_iso_date(meta.get("as_of"))
        if as_of_date is None:
            logger.warning("Ignoring cached universe in %s: missing or invalid as_of", cache_dir)
            return None

        ceiling_base = max(today, date.today()) if today is not None else date.today()
        if as_of_date > ceiling_base + timedelta(days=MAX_FUTURE_DAYS):
            logger.warning(
                "Ignoring cached universe in %s: as_of=%s exceeds max future horizon (%s + %dd)",
                cache_dir,
                as_of_date.isoformat(),
                ceiling_base.isoformat(),
                MAX_FUTURE_DAYS,
            )
            return None

        rows = _parse_csv_rows(csv_bytes.decode("utf-8"))
        errors = validate_rows(rows)
        if errors:
            logger.warning(
                "Ignoring cached universe in %s: integrity check failed (%s)",
                cache_dir,
                "; ".join(errors),
            )
            return None

        return UniverseTable(rows=rows, meta=meta, origin="cached")
    except (OSError, ValueError, TypeError, UnicodeDecodeError, json.JSONDecodeError, csv.Error) as exc:
        logger.warning("Ignoring corrupt cached universe in %s: %s", cache_dir, exc)
        return None


def load_active_table(*, today: date | None = None) -> UniverseTable:
    """Return the newer valid table between packaged data and user-local cache.

    A tie in ``as_of`` prefers the packaged table.
    """
    packaged = read_packaged_table()
    cached = read_cached_table(today=today)
    if cached is None:
        return packaged

    pkg_date = _parse_iso_date(packaged.meta.get("as_of"))
    cache_date = _parse_iso_date(cached.meta.get("as_of"))
    if cache_date is not None and (pkg_date is None or cache_date > pkg_date):
        return cached
    return packaged


def needs_universe_refresh(
    meta: Mapping[str, object],
    today: date,
    *,
    refresh_interval_days: int = REFRESH_INTERVAL_DAYS,
) -> bool:
    """Return ``True`` when the active universe list is due for an automatic refresh.

    A refresh is due if ``as_of`` is missing/invalid, a new calendar quarter has
    started since ``as_of``, or the list is at least ``refresh_interval_days`` old.
    A future-dated ``as_of`` (e.g. next-session effective date) is not due.
    """
    as_of_date = _parse_iso_date(meta.get("as_of"))
    if as_of_date is None:
        return True
    if as_of_date > today:
        return False
    if _year_quarter(today) > _year_quarter(as_of_date):
        return True
    return (today - as_of_date).days >= refresh_interval_days


def load_universe(
    index_or_path: str | Path = "XU100",
    *,
    sector: str | None = None,
    today: date | None = None,
) -> Universe:
    """Load official ``XU100`` / ``XU050`` / ``XU030`` universe or a custom ticker file.

    Never accesses the network. For official indices, selects the newer valid table
    between the packaged data and the user-local cache.

    Parameters
    ----------
    index_or_path:
        One of ``"XU100"``, ``"XU050"``, ``"XU030"`` (case-insensitive; ``BIST100``/``BIST50``/``BIST30``
        aliases accepted) or a path to a newline/CSV ticker file.
    sector:
        Optional official BIST sector code (e.g. ``XBANK``, ``XUSIN``, ``XUMAL``, ``XUHIZ``).
    today:
        Optional reference date for staleness and cache validation checks.
    """
    key = str(index_or_path).strip().upper()
    if key in _ALIAS_MAP:
        canonical = _ALIAS_MAP[key]
        table = load_active_table(today=today)
        col = canonical.lower()
        selected = [r for r in table.rows if getattr(r, col)]

        if sector is not None:
            sec = sector.strip().upper()
            selected = [r for r in selected if r.main_sector == sec or r.sub_sector == sec]

        as_of = str(table.meta.get("as_of", ""))
        period = str(table.meta.get("period", ""))
        source_url = str(table.meta.get("source_url", ""))

        stale_warning: str | None = None
        as_of_date = _parse_iso_date(as_of)
        if as_of_date is not None:
            ref_day = today or date.today()
            age_days = (ref_day - as_of_date).days
            rolled_over = _year_quarter(ref_day) > _year_quarter(as_of_date)
            if rolled_over or age_days > STALE_DAYS_WARNING:
                stale_warning = (
                    f"Universe list ({table.origin}) is {age_days} days old (as_of={as_of}); "
                    f"run 'bist-hurst universe update' to refresh from Borsa Istanbul."
                )
                logger.warning(stale_warning)

        uni_name = f"{canonical}/{sector.upper()}" if sector else canonical
        return Universe(
            name=uni_name,
            symbols=tuple(r.symbol for r in selected),
            constituents=tuple(selected),
            as_of=as_of,
            period=period,
            source_url=source_url,
            benchmark=BENCHMARK_SYMBOL,
            stale_warning=stale_warning,
            source_origin=table.origin,
        )

    # Custom file path
    path = Path(index_or_path)
    if not path.exists():
        raise ValueError(
            f"Unknown universe '{index_or_path}'. Expected XU100/XU050/XU030 or an existing file path."
        )
    text = path.read_text(encoding="utf-8-sig")
    symbols: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        token = line.split(",")[0].strip()
        if token.lower() in ("symbol", "ticker", "code"):
            continue
        sym = normalize_bist_symbol(token)
        if sym and sym not in symbols:
            symbols.append(sym)

    constituents = tuple(
        UniverseConstituent(
            symbol=s,
            name=s,
            main_sector="",
            sub_sector="",
            xu030=False,
            xu050=False,
            xu100=False,
        )
        for s in symbols
    )
    return Universe(
        name=path.stem,
        symbols=tuple(symbols),
        constituents=constituents,
        as_of=date.today().isoformat(),
        period="custom",
        source_url=str(path),
        benchmark=BENCHMARK_SYMBOL,
        source_origin="custom",
    )


def check_universe_integrity(*, today: date | None = None) -> list[str]:
    """Validate active XU100/XU050/XU030 counts, uniqueness, and subset invariants.

    Returns a list of error strings (empty list means all checks passed).
    """
    table = load_active_table(today=today)
    return validate_rows(table.rows)
