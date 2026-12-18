"""Official BIST index constituent loader (XU100, XU050, XU030, or custom file)."""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass
from datetime import date, datetime
from importlib import resources
from pathlib import Path

from ..data.provider import normalize_bist_symbol

logger = logging.getLogger("bist_hurst_regime.universe")

BENCHMARK_SYMBOL = "XU100"
STALE_DAYS_WARNING = 100
SUPPORTED_INDICES = ("XU100", "XU050", "XU030")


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


def _load_packaged_table() -> tuple[list[UniverseConstituent], dict[str, object]]:
    data_pkg = resources.files("bist_hurst_regime.universe").joinpath("data")
    csv_text = data_pkg.joinpath("bist_indices.csv").read_text(encoding="utf-8")
    meta = json.loads(data_pkg.joinpath("metadata.json").read_text(encoding="utf-8"))

    rows: list[UniverseConstituent] = []
    reader = csv.DictReader(csv_text.splitlines())
    for row in reader:
        rows.append(
            UniverseConstituent(
                symbol=normalize_bist_symbol(row["symbol"]),
                name=row.get("name", "").strip(),
                main_sector=row.get("main_sector", "").strip().upper(),
                sub_sector=row.get("sub_sector", "").strip().upper(),
                xu030=row.get("xu030", "0").strip() == "1",
                xu050=row.get("xu050", "0").strip() == "1",
                xu100=row.get("xu100", "0").strip() == "1",
            )
        )
    return rows, meta


def load_universe(
    index_or_path: str | Path = "XU100",
    *,
    sector: str | None = None,
    today: date | None = None,
) -> Universe:
    """Load official ``XU100`` / ``XU050`` / ``XU030`` universe or a custom ticker file.

    Parameters
    ----------
    index_or_path:
        One of ``"XU100"``, ``"XU050"``, ``"XU030"`` (case-insensitive; ``BIST100``/``BIST50``/``BIST30``
        aliases accepted) or a path to a newline/CSV ticker file.
    sector:
        Optional official BIST sector code (e.g. ``XBANK``, ``XUSIN``, ``XUMAL``, ``XUHIZ``).
    """
    alias_map = {
        "BIST100": "XU100",
        "BIST50": "XU050",
        "BIST30": "XU030",
        "XU100": "XU100",
        "XU050": "XU050",
        "XU030": "XU030",
    }

    key = str(index_or_path).strip().upper()
    if key in alias_map:
        canonical = alias_map[key]
        rows, meta = _load_packaged_table()
        col = canonical.lower()
        selected = [r for r in rows if getattr(r, col)]

        if sector is not None:
            sec = sector.strip().upper()
            selected = [r for r in selected if r.main_sector == sec or r.sub_sector == sec]

        as_of = str(meta.get("as_of", ""))
        period = str(meta.get("period", ""))
        source_url = str(meta.get("source_url", ""))

        stale_warning: str | None = None
        if as_of:
            ref_day = today or date.today()
            age_days = (ref_day - datetime.strptime(as_of, "%Y-%m-%d").date()).days
            if age_days > STALE_DAYS_WARNING:
                stale_warning = (
                    f"Packaged universe list is {age_days} days old (as_of={as_of}); "
                    f"run scripts/update_universe.py to refresh from Borsa Istanbul."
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
    )


def check_universe_integrity(*, today: date | None = None) -> list[str]:
    """Validate packaged XU100/XU050/XU030 counts, uniqueness, and subset invariants.

    Returns a list of error strings (empty list means all checks passed).
    """
    errors: list[str] = []
    u100 = load_universe("XU100", today=today)
    u50 = load_universe("XU050", today=today)
    u30 = load_universe("XU030", today=today)

    s100 = set(u100.symbols)
    s50 = set(u50.symbols)
    s30 = set(u30.symbols)

    if len(u100.symbols) != 100 or len(s100) != 100:
        errors.append(f"XU100 must have 100 unique symbols, got {len(u100.symbols)} ({len(s100)} unique)")
    if len(u50.symbols) != 50 or len(s50) != 50:
        errors.append(f"XU050 must have 50 unique symbols, got {len(u50.symbols)} ({len(s50)} unique)")
    if len(u30.symbols) != 30 or len(s30) != 30:
        errors.append(f"XU030 must have 30 unique symbols, got {len(u30.symbols)} ({len(s30)} unique)")
    if not s30.issubset(s50):
        errors.append(f"XU030 is not a subset of XU050: diff={sorted(s30 - s50)}")
    if not s50.issubset(s100):
        errors.append(f"XU050 is not a subset of XU100: diff={sorted(s50 - s100)}")
    return errors
