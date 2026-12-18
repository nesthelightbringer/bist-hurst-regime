"""Atomic CSV and JSON export utilities for ScanResult."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .scan import ScanResult


def export_csv(result: ScanResult, path: str | Path) -> Path:
    """Atomically export scan signals to a CSV file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    df = result.to_dataframe()
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, target)
    return target


def export_json(result: ScanResult, path: str | Path) -> Path:
    """Atomically export full scan result (metadata, signals, transitions) to JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    payload = result.to_dict()
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return target
