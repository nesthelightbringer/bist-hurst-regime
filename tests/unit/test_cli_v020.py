"""Offline unit tests for v0.2.0 CLI commands and flags."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from bist_hurst_regime.cli import main
from bist_hurst_regime.synthetic import generate_fgn, returns_to_prices
from bist_hurst_regime.viop.synthetic import generate_synthetic_viop


def _write_synthetic_viop_csvs(
    tmp_path: Path, *, underlying: str = "THYAO", n_days: int = 320, carry: float = 0.40
) -> tuple[Path, Path, Path]:
    """Write spot CSV, combined multi-contract VİOP CSV, and per-contract directory."""
    syn = generate_synthetic_viop(
        underlying=underlying,
        n_days=n_days,
        h=0.50,
        carry=carry,
        basis_noise=0.0005,
        seed=42,
    )

    spot_path = tmp_path / f"{underlying}_spot.csv"
    spot_df = pd.DataFrame(
        {
            "Date": [pd.Timestamp(d).date().isoformat() for d in syn.spot.index],
            "Close": syn.spot.to_numpy(dtype=float) * 0.90,  # simulated dividend-adjusted close
            "RawClose": syn.spot.to_numpy(dtype=float),
        }
    )
    spot_df.to_csv(spot_path, index=False)

    frames: list[pd.DataFrame] = []
    dir_path = tmp_path / f"{underlying}_viop_dir"
    dir_path.mkdir(parents=True, exist_ok=True)

    for bars in syn.contracts:
        frame = bars.df.copy()
        frame.insert(0, "Date", [pd.Timestamp(d).date().isoformat() for d in frame.index])
        frame["Contract"] = bars.spec.contract_code
        frame["Underlying"] = bars.spec.underlying
        frame["Expiry"] = bars.spec.expiry.isoformat()
        frame["Multiplier"] = bars.spec.multiplier
        frame["Currency"] = bars.spec.currency
        frames.append(frame)

        # In directory mode, omit Contract column to also exercise stem fallback.
        dir_frame = frame.drop(columns=["Contract"])
        dir_frame.to_csv(dir_path / f"{bars.spec.contract_code}.csv", index=False)

    combined_path = tmp_path / f"{underlying}_viop.csv"
    pd.concat(frames, ignore_index=True).to_csv(combined_path, index=False)
    return spot_path, combined_path, dir_path


def test_cli_estimate_without_diagnostics_keys_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    r = generate_fgn(250, 0.70, seed=13) * 0.015
    prices = returns_to_prices(r, s0=100.0)
    csv_path = tmp_path / "spot.csv"
    pd.DataFrame({"Date": pd.bdate_range("2024-01-02", periods=len(prices)), "Close": prices}).to_csv(
        csv_path, index=False
    )

    rc = main(["estimate", "--csv", str(csv_path), "--null", "gaussian", "--format", "json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert set(data.keys()) == {
        "n",
        "h_dfa",
        "h_dfa_corrected",
        "z_dfa",
        "ci_95",
        "r2_dfa",
        "p_gauss",
        "p_wild",
        "h_rs_al",
        "h_rs_al_corrected",
        "z_rs_al",
        "h_ghe_q1",
        "h_ghe_q2",
        "estimators_agree",
        "warnings",
    }
    assert "diagnostics" not in data


def test_cli_estimate_with_diagnostics_json_table_and_nulls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    r = generate_fgn(250, 0.70, seed=14) * 0.015
    prices = returns_to_prices(r, s0=100.0)
    csv_path = tmp_path / "spot_diag.csv"
    pd.DataFrame({"Date": pd.bdate_range("2024-01-02", periods=len(prices)), "Close": prices}).to_csv(
        csv_path, index=False
    )

    rc = main(
        [
            "estimate",
            "--csv",
            str(csv_path),
            "--null",
            "gaussian",
            "--diagnostics",
            "--format",
            "json",
        ]
    )
    assert rc == 0
    raw_out = capsys.readouterr().out
    assert "NaN" not in raw_out
    data = json.loads(raw_out)
    assert "diagnostics" in data
    assert set(data["diagnostics"].keys()) == {"lo_rs", "gph", "local_whittle"}
    assert math.isfinite(data["diagnostics"]["lo_rs"]["v_stat"])
    assert math.isfinite(data["diagnostics"]["gph"]["d"])
    assert math.isfinite(data["diagnostics"]["local_whittle"]["d"])

    rc_tbl = main(
        [
            "estimate",
            "--csv",
            str(csv_path),
            "--null",
            "gaussian",
            "--diagnostics",
            "--format",
            "table",
        ]
    )
    assert rc_tbl == 0
    tbl_out = capsys.readouterr().out
    assert "Lo Mod R/S" in tbl_out
    assert "GPH Spectral" in tbl_out
    assert "Local Whittle" in tbl_out

    # Short/constant series with --diagnostics must emit strict JSON null (never NaN).
    short_csv = tmp_path / "short.csv"
    pd.DataFrame({"Close": [100.0] * 15}).to_csv(short_csv, index=False)
    rc_short = main(
        [
            "estimate",
            "--csv",
            str(short_csv),
            "--null",
            "gaussian",
            "--diagnostics",
            "--format",
            "json",
        ]
    )
    assert rc_short == 0
    short_raw = capsys.readouterr().out
    assert "NaN" not in short_raw
    short_data = json.loads(short_raw)
    assert short_data["diagnostics"]["lo_rs"]["v_stat"] is None
    assert short_data["diagnostics"]["gph"]["d"] is None
    assert short_data["diagnostics"]["local_whittle"]["d"] is None


def test_cli_validate_suite_core_and_memory(capsys: pytest.CaptureFixture[str]) -> None:
    rc_core = main(["validate", "--suite", "core", "--quick", "--n", "250"])
    assert rc_core == 0
    out_core = capsys.readouterr().out
    assert "ALL 8/8 VALIDATION SCENARIOS PASSED" in out_core

    rc_mem = main(["validate", "--suite", "memory", "--m", "20"])
    assert rc_mem == 0
    out_mem = capsys.readouterr().out
    assert "|" in out_mem
    assert "Lo" in out_mem


def test_cli_viop_roll_json_table_and_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, combined_path, dir_path = _write_synthetic_viop_csvs(tmp_path)
    out_csv = tmp_path / "thyao_continuous.csv"

    rc = main(
        [
            "viop",
            "roll",
            "--contracts",
            str(combined_path),
            "--underlying",
            "THYAO",
            "--rule",
            "days_before_expiry",
            "--roll-days",
            "2",
            "--adjust",
            "ratio",
            "--price-field",
            "Settlement",
            "--out",
            str(out_csv),
            "--format",
            "json",
        ]
    )
    assert rc == 0
    raw = capsys.readouterr().out
    assert "NaN" not in raw
    payload = json.loads(raw)
    assert payload["underlying"] == "THYAO"
    assert payload["adjustment"] == "ratio"
    assert payload["n_rolls"] >= 1
    assert payload["quality"]["level"] == "good"
    assert out_csv.exists()
    out_df = pd.read_csv(out_csv)
    assert {"Date", "Close", "RawClose", "Contract", "Expiry", "DaysToExpiry"}.issubset(
        set(out_df.columns)
    )

    # Directory mode + table format.
    rc_tbl = main(
        [
            "viop",
            "roll",
            "--contracts",
            str(dir_path),
            "--rule",
            "volume_oi_crossover",
            "--crossover-metric",
            "either",
            "--format",
            "table",
        ]
    )
    assert rc_tbl == 0
    tbl_out = capsys.readouterr().out
    assert "THYAO" in tbl_out
    assert "Data Quality" in tbl_out


def test_cli_viop_divergence_json_and_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spot_path, combined_path, _ = _write_synthetic_viop_csvs(tmp_path, carry=0.40)

    rc = main(
        [
            "viop",
            "divergence",
            "--spot",
            str(spot_path),
            "--futures",
            str(combined_path),
            "--spot-column",
            "Close",
            "--spot-raw-column",
            "RawClose",
            "--window",
            "250",
            "--n-boot",
            "99",
            "--seed",
            "42",
            "--format",
            "json",
        ]
    )
    assert rc == 0
    raw = capsys.readouterr().out
    assert "NaN" not in raw
    payload = json.loads(raw)
    assert payload["underlying"] == "THYAO"
    assert payload["n"] == 250
    assert payload["n_boot"] == 99
    assert payload["ci_low"] <= payload["delta_h"] <= payload["ci_high"]
    assert 0.0 < payload["p_value"] <= 1.0
    assert abs(payload["mean_annualized_basis"] - 0.40) < 0.05

    rc_tbl = main(
        [
            "viop",
            "divergence",
            "--spot",
            str(spot_path),
            "--futures",
            str(combined_path),
            "--spot-raw-column",
            "RawClose",
            "--window",
            "250",
            "--n-boot",
            "99",
            "--format",
            "table",
        ]
    )
    assert rc_tbl == 0
    tbl = capsys.readouterr().out
    assert "Spot-Futures Divergence" in tbl
    assert "Delta H*" in tbl


def test_cli_viop_bad_csv_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_csv = tmp_path / "bad_viop.csv"
    pd.DataFrame({"Date": ["2024-01-02"], "Close": [100.0]}).to_csv(bad_csv, index=False)

    rc_roll = main(["viop", "roll", "--contracts", str(bad_csv)])
    assert rc_roll == 1
    assert "ERROR:" in capsys.readouterr().err

    rc_missing = main(["viop", "roll", "--contracts", str(tmp_path / "does_not_exist.csv")])
    assert rc_missing == 1
    assert "ERROR:" in capsys.readouterr().err

    spot_bad = tmp_path / "spot_no_date.csv"
    pd.DataFrame({"Price": [100.0, 101.0]}).to_csv(spot_bad, index=False)
    rc_div = main(["viop", "divergence", "--spot", str(spot_bad), "--futures", str(bad_csv)])
    assert rc_div == 1
    assert "ERROR:" in capsys.readouterr().err
