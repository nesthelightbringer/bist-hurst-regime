"""SQLite audit store for scan history, signals, and regime transitions."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

from platformdirs import user_data_dir

if TYPE_CHECKING:
    from .scan import ScanResult


class HistoryStore:
    """Append-only SQLite store for scan runs, signals, and bar-dated transitions."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        if db_path is None:
            data_dir = Path(user_data_dir("bist-hurst-regime"))
            data_dir.mkdir(parents=True, exist_ok=True)
            self.db_path = data_dir / "history.sqlite"
        else:
            self.db_path = Path(db_path)
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS scans (
                    scan_id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    universe_name TEXT NOT NULL,
                    universe_as_of TEXT NOT NULL,
                    signal_count INTEGER NOT NULL,
                    transition_count INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS signals (
                    scan_id TEXT NOT NULL,
                    bar_date TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    n INTEGER NOT NULL,
                    h_dfa REAL,
                    h_dfa_corrected REAL,
                    z_dfa REAL,
                    p_gauss REAL,
                    p_wild REAL,
                    fdr_q REAL,
                    fdr_significant INTEGER NOT NULL,
                    h_rs_al_corrected REAL,
                    h_ghe_q2 REAL,
                    regime TEXT NOT NULL,
                    confidence TEXT NOT NULL,
                    dq_level TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (scan_id, symbol, timeframe)
                );
                CREATE TABLE IF NOT EXISTS transitions (
                    scan_id TEXT NOT NULL,
                    bar_date TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    previous_regime TEXT NOT NULL,
                    new_regime TEXT NOT NULL,
                    h_dfa_corrected REAL,
                    z_dfa REAL,
                    confidence TEXT NOT NULL
                );
                """
            )

    def save_scan(self, result: ScanResult) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO scans
                (scan_id, started_at, universe_name, universe_as_of, signal_count, transition_count)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    result.scan_id,
                    result.started_at,
                    result.universe_name,
                    result.universe_as_of,
                    len(result.signals),
                    len(result.transitions),
                ),
            )
            conn.executemany(
                """
                INSERT OR REPLACE INTO signals
                (scan_id, bar_date, symbol, timeframe, n, h_dfa, h_dfa_corrected, z_dfa,
                 p_gauss, p_wild, fdr_q, fdr_significant, h_rs_al_corrected, h_ghe_q2,
                 regime, confidence, dq_level, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        result.scan_id,
                        s.bar_date,
                        s.symbol,
                        s.timeframe,
                        s.n,
                        s.h_dfa,
                        s.h_dfa_corrected,
                        s.z_dfa,
                        s.p_gauss,
                        s.p_wild,
                        s.fdr_q,
                        1 if s.fdr_significant else 0,
                        s.h_rs_al_corrected,
                        s.h_ghe_q2,
                        s.regime.value,
                        s.confidence.value,
                        s.dq_level.value,
                        json.dumps(s.to_dict(), ensure_ascii=False),
                    )
                    for s in result.signals
                ],
            )
            conn.executemany(
                """
                INSERT INTO transitions
                (scan_id, bar_date, symbol, timeframe, previous_regime, new_regime,
                 h_dfa_corrected, z_dfa, confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        result.scan_id,
                        t.bar_date,
                        t.symbol,
                        t.timeframe,
                        t.previous_regime.value,
                        t.new_regime.value,
                        t.h_dfa_corrected,
                        t.z_dfa,
                        t.confidence.value,
                    )
                    for t in result.transitions
                ],
            )

    def list_scans(self, limit: int = 20) -> list[dict[str, object]]:
        with self._connect() as conn:
            cur = conn.execute(
                """
                SELECT scan_id, started_at, universe_name, universe_as_of, signal_count, transition_count
                FROM scans
                ORDER BY started_at DESC
                LIMIT ?
                """,
                (limit,),
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]
