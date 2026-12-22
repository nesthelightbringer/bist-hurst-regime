"""Golden regression: the v0.1.2 spot scanner output must be 100% unchanged in v0.2.0.

``tests/data/golden_scan_v012.json`` was captured from the untouched ``0ab6a7f`` scanner on
deterministic synthetic CSV bars (fixed seeds) with a fixed ``now``. Regenerate ONLY from a
checkout of ``0ab6a7f`` via ``python tests/integration/test_spot_scan_golden.py --capture``.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from bist_hurst_regime.data.csv_provider import CSVDataProvider
from bist_hurst_regime.scanner import RegimeScanner, ScanConfig
from bist_hurst_regime.synthetic import (
    generate_fgn,
    generate_gbm_returns,
    inject_price_jump,
    returns_to_prices,
)

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "data" / "golden_scan_v012.json"
NOW = datetime(2026, 12, 18, 19, 0, tzinfo=ZoneInfo("Europe/Istanbul"))
N_BOOT = 99
SYMBOLS = ("PERS", "ANTI", "WALK", "DRIFT", "JUMP", "SHORT")
IGNORED_TOP = {"scan_id", "started_at"}
RTOL = 1e-9
ATOL = 1e-12


def _write_universe(directory: Path) -> CSVDataProvider:
    dates = pd.bdate_range("2023-01-02", periods=900)
    specs = {
        "PERS": generate_fgn(899, 0.85, seed=201) * 0.015 + 0.0005,
        "ANTI": generate_fgn(899, 0.18, seed=202) * 0.015 + 0.0005,
        "WALK": generate_fgn(899, 0.50, seed=203) * 0.015 + 0.0005,
        "DRIFT": generate_gbm_returns(899, mu=0.002, sigma=0.018, seed=204),
        "JUMP": generate_fgn(899, 0.50, seed=205) * 0.015,
        "XU100": generate_gbm_returns(899, mu=0.001, sigma=0.014, seed=206),
    }
    for sym, rets in specs.items():
        closes = returns_to_prices(rets, s0=100.0)
        if sym == "JUMP":
            closes = inject_price_jump(closes, 800, factor=0.5)
        pd.DataFrame(
            {
                "Date": dates,
                "Open": closes * 0.999,
                "High": closes * 1.01,
                "Low": closes * 0.99,
                "Close": closes,
                "Volume": np.full(len(dates), 500_000.0),
            }
        ).to_csv(directory / f"{sym}.csv", index=False)
    # Too short for any window -> must land in ``skipped`` identically.
    short_dates = pd.bdate_range("2026-09-01", periods=40)
    short_closes = returns_to_prices(generate_gbm_returns(39, mu=0.0, sigma=0.01, seed=207), s0=50.0)
    pd.DataFrame(
        {"Date": short_dates, "Close": short_closes, "Volume": np.full(len(short_dates), 1e5)}
    ).to_csv(directory / "SHORT.csv", index=False)
    return CSVDataProvider(directory)


def run_golden_scan(directory: Path) -> dict[str, Any]:
    provider = _write_universe(directory)
    scanner = RegimeScanner(provider=provider)
    cfg = ScanConfig(
        symbols=SYMBOLS,
        timeframes=("D", "W", "M"),
        null_mode="wild",
        n_boot=N_BOOT,
        seed=20261218,
        use_cache=False,
        save_history=False,
        auto_update_universe=False,
    )
    res = scanner.run(cfg, now=NOW)
    out: dict[str, Any] = json.loads(json.dumps(res.to_dict(), allow_nan=False))
    prof = scanner.analyze_ticker("PERS", timeframes=("D", "W"), config=cfg, now=NOW)
    out["profile_PERS"] = {
        "signals": json.loads(json.dumps([s.to_dict() for s in prof.signals], allow_nan=False)),
        "estimates": {
            tf: {"h": float(e.h), "h_corrected": float(e.h_corrected), "z": float(e.z), "n": int(e.n)}
            for tf, e in sorted(prof.estimates.items())
        },
        "history_len": {tf: int(len(idx)) for tf, (idx, _) in sorted(prof.histories.items())},
    }
    return out


def _close(a: float, b: float, *, tol_abs: float | None = None) -> bool:
    if tol_abs is not None and abs(a - b) <= tol_abs:
        return True
    return math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL)


def _compare(path: str, got: Any, want: Any, errors: list[str], *, boot_tol: float) -> None:
    leaf = path.rsplit(".", 1)[-1].split("[")[0]
    if isinstance(want, dict):
        if not isinstance(got, dict) or set(got) != set(want):
            errors.append(f"{path}: keys differ {sorted(set(got) ^ set(want)) if isinstance(got, dict) else type(got)}")
            return
        for k in want:
            if path == "" and k in IGNORED_TOP:
                continue
            _compare(f"{path}.{k}" if path else k, got[k], want[k], errors, boot_tol=boot_tol)
    elif isinstance(want, list):
        if not isinstance(got, list) or len(got) != len(want):
            errors.append(f"{path}: list length {len(got) if isinstance(got, list) else got!r} != {len(want)}")
            return
        for i, (g, w) in enumerate(zip(got, want, strict=True)):
            _compare(f"{path}[{i}]", g, w, errors, boot_tol=boot_tol)
    elif isinstance(want, bool) or want is None or isinstance(want, str):
        if got != want:
            errors.append(f"{path}: {got!r} != {want!r}")
    elif isinstance(want, int | float):
        if isinstance(got, bool) or not isinstance(got, int | float):
            errors.append(f"{path}: {got!r} != {want!r}")
        elif leaf in ("p_wild", "fdr_q"):
            if not _close(float(got), float(want), tol_abs=boot_tol):
                errors.append(f"{path}: {got!r} vs {want!r} (bootstrap tol {boot_tol})")
        elif not _close(float(got), float(want)):
            errors.append(f"{path}: {got!r} != {want!r} (rtol {RTOL})")
    elif got != want:
        errors.append(f"{path}: {got!r} != {want!r}")


@pytest.fixture(scope="module")
def golden() -> dict[str, Any]:
    assert GOLDEN_PATH.exists(), f"missing golden file {GOLDEN_PATH}"
    data: dict[str, Any] = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    return data


@pytest.fixture(scope="module")
def current(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return run_golden_scan(tmp_path_factory.mktemp("golden_csv"))


def test_golden_file_is_meaningful(golden: dict[str, Any]) -> None:
    assert golden["signal_count"] >= 10
    regimes = {s["regime"] for s in golden["signals"]}
    assert len(regimes) >= 2, "golden scan should exercise more than one regime label"
    assert any(s["p_wild"] is not None for s in golden["signals"])
    assert any(s["fdr_q"] is not None for s in golden["signals"])
    assert golden["skipped"], "golden scan should exercise the skipped path"
    assert any(s["dq_level"] != "OK" for s in golden["signals"]) or any(
        s["dq_flags"] for s in golden["signals"]
    )


def test_spot_scan_unchanged_vs_v012(current: dict[str, Any], golden: dict[str, Any]) -> None:
    boot_tol = 2.0 / (N_BOOT + 1)
    errors: list[str] = []
    _compare("", current, golden, errors, boot_tol=boot_tol)
    assert not errors, "spot scan drifted from v0.1.2 golden:\n" + "\n".join(errors[:25])


def test_spot_scan_regime_labels_exact(current: dict[str, Any], golden: dict[str, Any]) -> None:
    got = [(s["symbol"], s["timeframe"], s["regime"], s["previous_regime"], s["confidence"], s["transitioned"])
           for s in current["signals"]]
    want = [(s["symbol"], s["timeframe"], s["regime"], s["previous_regime"], s["confidence"], s["transitioned"])
            for s in golden["signals"]]
    assert got == want
    assert current["skipped"] == golden["skipped"]
    assert current["transitions"] == golden["transitions"]


def test_spot_scan_signal_dict_schema_unchanged(current: dict[str, Any], golden: dict[str, Any]) -> None:
    assert set(current) == set(golden)
    for g, w in zip(current["signals"], golden["signals"], strict=True):
        assert list(g) == list(w)  # same keys in the same order -> exports unchanged


if __name__ == "__main__":  # pragma: no cover - golden capture helper
    import tempfile

    if "--capture" not in sys.argv:
        raise SystemExit("pass --capture to (re)write the golden file from the CURRENT scanner")
    with tempfile.TemporaryDirectory() as td:
        captured = run_golden_scan(Path(td))
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_PATH.write_text(json.dumps(captured, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    print(f"wrote {GOLDEN_PATH} ({captured['signal_count']} signals)")
