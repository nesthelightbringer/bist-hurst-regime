"""Fetch official BIST index constituents (XU100, XU050, XU030) from Borsa Istanbul.

Source: https://www.borsaistanbul.com/datum/hisse_endeks_ds.csv

Usage:
    python scripts/update_universe.py
"""

from __future__ import annotations

import csv
import io
import json
import urllib.request
from datetime import datetime
from pathlib import Path

import pandas as pd

BORSA_ISTANBUL_URL = "https://www.borsaistanbul.com/datum/hisse_endeks_ds.csv"

MAIN_SECTORS = ("XUSIN", "XUMAL", "XUHIZ", "XUTEK")
SUB_SECTORS = (
    "XBANK", "XHOLD", "XSGRT", "XGMYO", "XFINK", "XARAC",
    "XELKT", "XULAS", "XILET", "XTCRT", "XTRZM", "XSPOR", "XINSA", "XBLSM",
    "XGIDA", "XKMYA", "XMANA", "XMESY", "XTAST", "XTEKS", "XKAGT", "XMADN",
)


def fetch_and_build_universe(url: str = BORSA_ISTANBUL_URL) -> tuple[list[dict[str, str]], dict[str, object]]:
    """Download Borsa Istanbul official constituent CSV and build normalized XU100 records."""
    req = urllib.request.Request(url, headers={"User-Agent": "bist-hurst-regime/0.1"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw_text = resp.read().decode("utf-8-sig")

    lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    if len(lines) < 3:
        raise RuntimeError("Unexpected format from Borsa Istanbul constituent CSV")

    # Line 0 is Turkish header, Line 1 is English header, data starts at Line 2
    csv_body = "\n".join([lines[0]] + lines[2:])
    df = pd.read_csv(io.StringIO(csv_body), sep=";", dtype=str)
    df.columns = [c.strip() for c in df.columns]

    code_col = df.columns[0]
    name_col = df.columns[1]
    idx_col = df.columns[2]
    date_col = df.columns[5]

    df["symbol"] = df[code_col].str.strip().str.split(".").str[0].str.upper()
    df["name"] = df[name_col].str.strip()
    df["index_code"] = df[idx_col].str.strip().str.upper()

    raw_date = str(df[date_col].dropna().iloc[0]).strip()
    as_of_dt = datetime.strptime(raw_date, "%d/%m/%Y")
    as_of_iso = as_of_dt.strftime("%Y-%m-%d")
    quarter = (as_of_dt.month - 1) // 3 + 1
    period = f"{as_of_dt.year}-Q{quarter}"

    xu100_df = df[df["index_code"] == "XU100"].drop_duplicates(subset=["symbol"])
    xu050_set = set(df[df["index_code"] == "XU050"]["symbol"])
    xu030_set = set(df[df["index_code"] == "XU030"]["symbol"])
    xu100_set = set(xu100_df["symbol"])

    # Validate official index invariants
    if len(xu100_set) != 100:
        raise RuntimeError(f"Expected 100 XU100 constituents, got {len(xu100_set)}")
    if len(xu050_set) != 50:
        raise RuntimeError(f"Expected 50 XU050 constituents, got {len(xu050_set)}")
    if len(xu030_set) != 30:
        raise RuntimeError(f"Expected 30 XU030 constituents, got {len(xu030_set)}")
    if not xu030_set.issubset(xu050_set) or not xu050_set.issubset(xu100_set):
        raise RuntimeError("Index subset invariant failed (XU030 <= XU050 <= XU100)")

    # Build official sector lookup per symbol
    sym_indices: dict[str, set[str]] = {}
    for sym, idx_code in zip(df["symbol"], df["index_code"], strict=True):
        if sym in xu100_set:
            sym_indices.setdefault(sym, set()).add(idx_code)

    records: list[dict[str, str]] = []
    for _, row in xu100_df.sort_values("symbol").iterrows():
        sym = str(row["symbol"])
        indices = sym_indices.get(sym, set())
        main_sec = next((s for s in MAIN_SECTORS if s in indices), "")
        sub_sec = next((s for s in SUB_SECTORS if s in indices), "")
        records.append(
            {
                "symbol": sym,
                "name": str(row["name"]),
                "main_sector": main_sec,
                "sub_sector": sub_sec,
                "xu030": "1" if sym in xu030_set else "0",
                "xu050": "1" if sym in xu050_set else "0",
                "xu100": "1",
            }
        )

    metadata: dict[str, object] = {
        "as_of": as_of_iso,
        "period": period,
        "source": "Borsa Istanbul official equity index constituents",
        "source_url": url,
        "benchmark": "XU100",
        "counts": {
            "XU100": len(xu100_set),
            "XU050": len(xu050_set),
            "XU030": len(xu030_set),
        },
    }
    return records, metadata


def main() -> None:
    data_dir = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "bist_hurst_regime"
        / "universe"
        / "data"
    )
    data_dir.mkdir(parents=True, exist_ok=True)

    records, metadata = fetch_and_build_universe()
    csv_path = data_dir / "bist_indices.csv"
    meta_path = data_dir / "metadata.json"

    fieldnames = ["symbol", "name", "main_sector", "sub_sector", "xu030", "xu050", "xu100"]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated official BIST universe ({metadata['as_of']} / {metadata['period']}): {csv_path}")


if __name__ == "__main__":
    main()
