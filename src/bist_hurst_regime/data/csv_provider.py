"""CSV DataProvider for offline testing and bring-your-own-data workflows."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .calendar import normalize_datetime_index
from .provider import Bars, assert_no_cloned_series, normalize_bist_symbol


class CSVDataProvider:
    """Load per-symbol OHLCV CSV files from a directory or explicit path mapping."""

    def __init__(
        self,
        directory: str | Path | None = None,
        *,
        files: dict[str, str | Path] | None = None,
        date_column: str = "Date",
        close_column: str = "Close",
    ) -> None:
        self.directory = Path(directory) if directory is not None else None
        self.files = {normalize_bist_symbol(k): Path(v) for k, v in (files or {}).items()}
        self.date_column = date_column
        self.close_column = close_column

    def _resolve_path(self, symbol: str) -> Path | None:
        sym = normalize_bist_symbol(symbol)
        if sym in self.files:
            return self.files[sym]
        if self.directory is None:
            return None
        for candidate in (
            self.directory / f"{sym}.csv",
            self.directory / f"{sym}.IS.csv",
            self.directory / f"{sym.lower()}.csv",
        ):
            if candidate.exists():
                return candidate
        return None

    def fetch_batch(
        self,
        symbols: list[str],
        *,
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
    ) -> dict[str, Bars]:
        out: dict[str, Bars] = {}
        for raw_sym in symbols:
            sym = normalize_bist_symbol(raw_sym)
            path = self._resolve_path(sym)
            if path is None or not path.exists():
                continue
            df = pd.read_csv(path)
            if self.date_column in df.columns:
                df[self.date_column] = pd.to_datetime(df[self.date_column])
                df = df.set_index(self.date_column)
            else:
                df.index = pd.to_datetime(df.iloc[:, 0])
            if self.close_column != "Close" and self.close_column in df.columns:
                df = df.rename(columns={self.close_column: "Close"})
            df = normalize_datetime_index(df)
            if start is not None:
                df = df.loc[df.index >= pd.Timestamp(start)]
            if end is not None:
                df = df.loc[df.index <= pd.Timestamp(end)]
            out[sym] = Bars(symbol=sym, interval=interval, df=df)

        assert_no_cloned_series(out)
        return out
