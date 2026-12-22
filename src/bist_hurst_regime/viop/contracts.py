"""VİOP single-stock futures contract specs, bar containers, and plain-CSV loaders.

Only plain CSV is supported (no proprietary binary formats). Two layouts are accepted:

* **single file**: one CSV holding one or many contracts, distinguished by ``Contract``;
* **directory**: one or more ``*.csv`` files; a missing ``Contract`` column falls back to the
  file stem.

Required columns: ``Date, Contract, Underlying, Expiry, Close, Settlement, Volume,
OpenInterest``. Optional: ``Open, High, Low, Multiplier, Currency``. Dates must be strict ISO
(``YYYY-MM-DD``) unless ``date_format`` is given.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "BAR_COLUMNS",
    "ContractDataError",
    "FuturesContractBars",
    "FuturesContractSpec",
    "load_contracts",
]

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Date",
    "Contract",
    "Underlying",
    "Expiry",
    "Close",
    "Settlement",
    "Volume",
    "OpenInterest",
)
OPTIONAL_PRICE_COLUMNS: tuple[str, ...] = ("Open", "High", "Low")
PRICE_COLUMNS: tuple[str, ...] = ("Open", "High", "Low", "Close", "Settlement")
#: Columns of ``FuturesContractBars.df`` (optional OHLC columns appear only if supplied).
BAR_COLUMNS: tuple[str, ...] = ("Close", "Settlement", "Volume", "OpenInterest")

_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DEFAULT_DATE_FORMAT = "%Y-%m-%d"
DEFAULT_MULTIPLIER = 100.0
DEFAULT_CURRENCY = "TRY"


class ContractDataError(ValueError):
    """Raised for malformed or inconsistent VİOP contract data."""


@dataclass(frozen=True)
class FuturesContractSpec:
    """Static specification of one futures contract."""

    contract_code: str
    underlying: str
    expiry: date
    multiplier: float = 100.0
    currency: str = "TRY"


@dataclass(frozen=True, eq=False)
class FuturesContractBars:
    """Daily bars of one contract.

    ``df`` has a ``DatetimeIndex`` (named ``Date``, ascending, unique) and float columns
    ``Close``, ``Settlement``, ``Volume``, ``OpenInterest`` (plus any optional OHLC columns).
    """

    spec: FuturesContractSpec
    df: pd.DataFrame


def _parse_dates(
    values: pd.Series, date_format: str, column: str, source: str
) -> pd.DatetimeIndex:
    text = values.astype(str).str.strip()
    if date_format == _DEFAULT_DATE_FORMAT:
        bad = ~text.str.match(_ISO_RE)
        if bool(bad.any()):
            sample = text[bad].iloc[0]
            raise ContractDataError(
                f"{source}: column {column!r} must be strict ISO YYYY-MM-DD "
                f"(got {sample!r}); pass date_format= for other layouts"
            )
    try:
        parsed = pd.to_datetime(text, format=date_format, errors="coerce")
    except (ValueError, TypeError) as exc:  # pragma: no cover - defensive
        raise ContractDataError(f"{source}: cannot parse {column!r}: {exc}") from exc
    if bool(parsed.isna().any()):
        sample = text[parsed.isna()].iloc[0]
        raise ContractDataError(
            f"{source}: column {column!r} value {sample!r} does not match {date_format!r}"
        )
    result: pd.DatetimeIndex = pd.DatetimeIndex(parsed.dt.normalize())
    return result


def _numeric(values: pd.Series, column: str, source: str) -> pd.Series:
    stripped = values.astype(str).str.strip()
    blank = stripped.eq("") | stripped.str.lower().isin(["nan", "none", "null"])
    out = pd.to_numeric(stripped.where(~blank), errors="coerce")
    garbage = out.isna() & ~blank
    if bool(garbage.any()):
        raise ContractDataError(
            f"{source}: column {column!r} has non-numeric value {stripped[garbage].iloc[0]!r}"
        )
    arr = out.to_numpy(dtype=np.float64)
    if bool(np.isinf(arr).any()):
        raise ContractDataError(f"{source}: column {column!r} contains infinite values")
    typed: pd.Series = out.astype(np.float64)
    return typed


def _read_frame(path: Path, date_format: str, *, stem_fallback: bool) -> pd.DataFrame:
    source = str(path)
    try:
        raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise ContractDataError(f"{source}: cannot read CSV: {exc}") from exc
    canonical = {c.lower(): c for c in (*REQUIRED_COLUMNS, *OPTIONAL_PRICE_COLUMNS)}
    canonical["multiplier"] = "Multiplier"
    canonical["currency"] = "Currency"
    raw.columns = pd.Index([canonical.get(str(c).strip().lower(), str(c).strip()) for c in raw.columns])
    if raw.columns.duplicated().any():
        raise ContractDataError(f"{source}: duplicate column names")
    if "Contract" not in raw.columns and stem_fallback:
        raw["Contract"] = path.stem
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ContractDataError(f"{source}: missing required columns {missing}")
    if raw.empty:
        raise ContractDataError(f"{source}: no data rows")
    frame = pd.DataFrame(index=raw.index)
    frame["Date"] = _parse_dates(raw["Date"], date_format, "Date", source)
    frame["Expiry"] = _parse_dates(raw["Expiry"], date_format, "Expiry", source)
    frame["Contract"] = raw["Contract"].astype(str).str.strip()
    frame["Underlying"] = raw["Underlying"].astype(str).str.strip()
    if bool((frame["Contract"] == "").any()) or bool((frame["Underlying"] == "").any()):
        raise ContractDataError(f"{source}: empty Contract or Underlying value")
    for col in (*PRICE_COLUMNS, "Volume", "OpenInterest"):
        if col in raw.columns:
            frame[col] = _numeric(raw[col], col, source)
    if "Multiplier" in raw.columns:
        frame["Multiplier"] = _numeric(raw["Multiplier"], "Multiplier", source)
    if "Currency" in raw.columns:
        frame["Currency"] = raw["Currency"].astype(str).str.strip()
    result_frame: pd.DataFrame = frame
    return result_frame


def _collect_files(path: Path) -> tuple[list[Path], bool]:
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".csv")
        if not files:
            raise ContractDataError(f"{path}: directory contains no *.csv files")
        return files, True
    if path.is_file():
        return [path], False
    raise ContractDataError(f"{path}: no such file or directory")


def _build_bars(code: str, group: pd.DataFrame) -> FuturesContractBars:
    where = f"contract {code!r}"
    underlyings = group["Underlying"].unique()
    if len(underlyings) != 1:
        raise ContractDataError(f"{where}: Underlying varies within a contract")
    expiries = group["Expiry"].unique()
    if len(expiries) != 1:
        raise ContractDataError(f"{where}: Expiry varies within a contract")
    multiplier = DEFAULT_MULTIPLIER
    if "Multiplier" in group.columns:
        mult = group["Multiplier"].fillna(DEFAULT_MULTIPLIER)
        if mult.nunique() != 1:
            raise ContractDataError(f"{where}: Multiplier varies within a contract")
        multiplier = float(mult.iloc[0])
        if not np.isfinite(multiplier) or multiplier <= 0.0:
            raise ContractDataError(f"{where}: Multiplier must be positive")
    currency = DEFAULT_CURRENCY
    if "Currency" in group.columns:
        cur = group["Currency"].fillna(DEFAULT_CURRENCY).replace("", DEFAULT_CURRENCY)
        if cur.nunique() != 1:
            raise ContractDataError(f"{where}: Currency varies within a contract")
        currency = str(cur.iloc[0])
    if bool(group["Date"].duplicated().any()):
        dup = group.loc[group["Date"].duplicated(), "Date"].iloc[0]
        raise ContractDataError(f"{where}: duplicate date {pd.Timestamp(dup).date()}")
    for col in PRICE_COLUMNS:
        if col in group.columns:
            vals = group[col].to_numpy(dtype=np.float64)
            if bool(np.any(vals[np.isfinite(vals)] <= 0.0)):
                raise ContractDataError(f"{where}: non-positive {col} price")
    for col in ("Volume", "OpenInterest"):
        if col in group.columns:
            vals = group[col].to_numpy(dtype=np.float64)
            if bool(np.any(vals[np.isfinite(vals)] < 0.0)):
                raise ContractDataError(f"{where}: negative {col}")
    cols = [c for c in ("Open", "High", "Low") if c in group.columns]
    cols += ["Close", "Settlement"]
    for col in ("Volume", "OpenInterest"):
        if col in group.columns:
            cols.append(col)
    df = group.set_index("Date")[cols].sort_index().astype(np.float64)
    df.index = pd.DatetimeIndex(df.index, name="Date")
    for col in ("Volume", "OpenInterest"):
        if col not in df.columns:
            df[col] = np.nan
    spec = FuturesContractSpec(
        contract_code=code,
        underlying=str(underlyings[0]),
        expiry=pd.Timestamp(expiries[0]).date(),
        multiplier=multiplier,
        currency=currency,
    )
    return FuturesContractBars(spec=spec, df=df)


def load_contracts(
    path: str | Path,
    *,
    underlying: str | None = None,
    contracts: Sequence[str] | None = None,
    date_format: str = "%Y-%m-%d",
) -> tuple[FuturesContractBars, ...]:
    """Load VİOP futures contracts from a CSV file or a directory of CSV files.

    Parameters
    ----------
    path:
        A CSV file (many contracts distinguished by ``Contract``) or a directory of CSVs
        (``Contract`` falls back to the file stem when the column is absent).
    underlying:
        Keep only this underlying (case-insensitive).
    contracts:
        Keep only these contract codes. Use it to disambiguate several contracts that share
        the same ``(underlying, expiry)`` (e.g. standard and N1/N2 listings).
    date_format:
        ``strptime`` format of ``Date`` and ``Expiry``; strict ISO by default.

    Returns
    -------
    Tuple of ``FuturesContractBars`` sorted by ``(expiry, underlying, contract_code)``.
    """
    root = Path(path)
    files, is_dir = _collect_files(root)
    frames: list[pd.DataFrame] = []
    for file in files:
        frames.append(_read_frame(file, date_format, stem_fallback=is_dir))
    data = pd.concat(frames, ignore_index=True, sort=False)

    if underlying is not None:
        data = data[data["Underlying"].str.upper() == underlying.strip().upper()]
        if data.empty:
            raise ContractDataError(f"no rows for underlying {underlying!r}")
    if contracts is not None:
        wanted = [str(c).strip() for c in contracts]
        unknown = sorted(set(wanted) - set(data["Contract"]))
        if unknown:
            raise ContractDataError(f"unknown contract codes requested: {unknown}")
        data = data[data["Contract"].isin(wanted)]
    if data.empty:
        raise ContractDataError("no contract rows after filtering")

    bars: list[FuturesContractBars] = []
    for code, group in data.groupby("Contract", sort=True):
        bars.append(_build_bars(str(code), group.copy()))

    seen: dict[tuple[str, date], str] = {}
    for item in bars:
        key = (item.spec.underlying.upper(), item.spec.expiry)
        if key in seen:
            raise ContractDataError(
                f"contracts {seen[key]!r} and {item.spec.contract_code!r} share underlying/expiry "
                f"{key[0]} {key[1].isoformat()}; select one with contracts=[...]"
            )
        seen[key] = item.spec.contract_code
    bars.sort(key=lambda b: (b.spec.expiry, b.spec.underlying, b.spec.contract_code))
    return tuple(bars)
