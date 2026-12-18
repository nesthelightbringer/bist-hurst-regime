"""Offline smoke tests for all CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from bist_hurst_regime.cli import main
from bist_hurst_regime.synthetic import generate_fgn, returns_to_prices


def test_cli_universe_check_and_show(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["universe", "check"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "XU100=100" in out

    rc2 = main(["universe", "show", "--index", "XU030"])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "Count: 30" in out2


def test_cli_estimate_csv_json_and_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    r = generate_fgn(250, 0.75, seed=9) * 0.015
    prices = returns_to_prices(r, s0=100.0)
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame({"Date": pd.bdate_range("2024-01-02", periods=len(prices)), "Close": prices}).to_csv(
        csv_path, index=False
    )

    rc = main(["estimate", "--csv", str(csv_path), "--null", "gaussian", "--format", "json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["n"] == 250
    assert data["h_dfa_corrected"] > 0.55

    rc_tbl = main(["estimate", "--csv", str(csv_path), "--null", "gaussian", "--format", "table"])
    assert rc_tbl == 0
    assert "DFA-1" in capsys.readouterr().out


def test_cli_validate_quick(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["validate", "--quick", "--n", "250"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "ALL 8/8 VALIDATION SCENARIOS PASSED" in out
