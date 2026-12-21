"""Offline smoke tests for all CLI commands."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from bist_hurst_regime import cli
from bist_hurst_regime.cli import main
from bist_hurst_regime.scanner import RegimeScanner, ScanConfig, ScanResult
from bist_hurst_regime.synthetic import generate_fgn, returns_to_prices
from bist_hurst_regime.universe.loader import read_packaged_table
from bist_hurst_regime.universe.updater import (
    IndexDiff,
    UniverseDiff,
    UniverseUpdateError,
    UpdateResult,
)


def test_cli_universe_check_and_show(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["universe", "check"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "XU100=100" in out

    rc2 = main(["universe", "show", "--index", "XU030"])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "Count: 30" in out2


def test_cli_universe_check_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["universe", "check", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert set(data.keys()) == {
        "ok",
        "errors",
        "as_of",
        "period",
        "source_origin",
        "counts",
        "stale_warning",
        "refresh_due",
    }
    assert data["ok"] is True
    assert data["errors"] == []
    assert data["counts"] == {"XU100": 100, "XU050": 50, "XU030": 30}
    assert data["source_origin"] in ("packaged", "cached")
    assert isinstance(data["refresh_due"], bool)


def test_cli_universe_update_success(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    table = read_packaged_table()
    diff = UniverseDiff(
        indices={
            "XU100": IndexDiff(added=("AAA",), removed=("BBB",)),
            "XU050": IndexDiff(added=(), removed=()),
            "XU030": IndexDiff(added=(), removed=()),
        },
        sector_changes=(("TCELL", "", "XILTM"),),
        name_changes=(),
        period_change=("2026-Q4", "2027-Q1"),
    )
    seen_force: list[bool] = []

    def _fake_update(*, force: bool = False, today: date | None = None) -> UpdateResult:
        seen_force.append(force)
        return UpdateResult(
            status="updated",
            table=table,
            diff=diff,
            notices=("Unknown sector code XFOO; kept previous sector XUSIN",),
        )

    monkeypatch.setattr(cli, "update_universe", _fake_update)

    rc = main(["universe", "update"])
    assert rc == 0
    assert seen_force == [False]
    out = capsys.readouterr().out
    assert "XU100: +AAA, -BBB" in out
    assert "TCELL" in out and "XILTM" in out
    assert "Unknown sector code XFOO" in out

    rc_json = main(["universe", "update", "--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "updated"
    assert payload["diff"]["indices"]["XU100"]["added"] == ["AAA"]
    assert payload["diff"]["indices"]["XU100"]["removed"] == ["BBB"]
    assert payload["notices"] == ["Unknown sector code XFOO; kept previous sector XUSIN"]


def test_cli_universe_update_fresh_and_force(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    table = read_packaged_table()
    calls: list[bool] = []

    def _fake_update(*, force: bool = False, today: date | None = None) -> UpdateResult:
        calls.append(force)
        if not force:
            return UpdateResult(status="fresh", table=table)
        empty_diff = UniverseDiff(
            indices={
                "XU100": IndexDiff(added=(), removed=()),
                "XU050": IndexDiff(added=(), removed=()),
                "XU030": IndexDiff(added=(), removed=()),
            },
            sector_changes=(),
            name_changes=(),
            period_change=None,
        )
        return UpdateResult(status="unchanged", table=table, diff=empty_diff)

    monkeypatch.setattr(cli, "update_universe", _fake_update)

    rc_fresh = main(["universe", "update"])
    assert rc_fresh == 0
    assert "up to date" in capsys.readouterr().out

    rc_force = main(["universe", "update", "--force"])
    assert rc_force == 0
    out_force = capsys.readouterr().out
    assert "unchanged" in out_force
    assert "XU100: no changes" in out_force
    assert calls == [False, True]


def test_cli_universe_update_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    table = read_packaged_table()
    expected_as_of = str(table.meta.get("as_of", ""))

    def _fake_fail(*, force: bool = False, today: date | None = None) -> UpdateResult:
        raise UniverseUpdateError("connection timed out")

    monkeypatch.setattr(cli, "update_universe", _fake_fail)

    rc = main(["universe", "update"])
    assert rc == 1
    captured = capsys.readouterr()
    assert "connection timed out" in captured.err
    assert expected_as_of in captured.err
    assert "packaged" in captured.err

    rc_json = main(["universe", "update", "--json"])
    assert rc_json == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "failed"
    assert payload["error"] == "connection timed out"
    assert payload["as_of"] == expected_as_of
    assert payload["source_origin"] == "packaged"


def test_cli_scan_no_universe_update_flag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen_configs: list[ScanConfig] = []

    def _fake_run(
        self: RegimeScanner,
        config: ScanConfig | None = None,
        *,
        now: object = None,
        progress_cb: object = None,
    ) -> ScanResult:
        cfg = config or ScanConfig()
        seen_configs.append(cfg)
        return ScanResult(
            scan_id="test",
            started_at="2026-12-22T19:00:00+03:00",
            universe_name=cfg.index,
            universe_as_of="2026-12-22",
            signals=(),
            transitions=(),
            skipped=(),
            warnings=(),
        )

    monkeypatch.setattr(RegimeScanner, "run", _fake_run)

    rc1 = main(["scan", "--index", "XU030", "--no-save", "--format", "json"])
    assert rc1 == 0
    capsys.readouterr()

    rc2 = main(
        ["scan", "--index", "XU030", "--no-save", "--no-universe-update", "--format", "json"]
    )
    assert rc2 == 0
    capsys.readouterr()

    assert len(seen_configs) == 2
    assert seen_configs[0].auto_update_universe is True
    assert seen_configs[1].auto_update_universe is False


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
