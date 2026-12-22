"""Unit tests for VİOP contract specs and CSV loading."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pytest

from bist_hurst_regime.viop import (
    ContractDataError,
    FuturesContractBars,
    FuturesContractSpec,
    load_contracts,
)

HEADER = "Date,Contract,Underlying,Expiry,Close,Settlement,Volume,OpenInterest"


def _write(path: Path, rows: list[str], header: str = HEADER) -> Path:
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


def _two_contracts(path: Path) -> Path:
    return _write(
        path,
        [
            "2024-02-01,F_THYAO0324,THYAO,2024-03-29,101,100.5,500,900",
            "2024-02-02,F_THYAO0324,THYAO,2024-03-29,102,101.5,600,950",
            "2024-01-02,F_THYAO0224,THYAO,2024-02-29,99,98.5,700,1000",
            "2024-01-03,F_THYAO0224,THYAO,2024-02-29,100,99.5,,",
            "2024-01-02,F_AKBNK0224,AKBNK,2024-02-29,50,49.5,10,20",
        ],
    )


def test_single_file_sorted_by_expiry_and_typed(tmp_path: Path) -> None:
    chain = load_contracts(_two_contracts(tmp_path / "all.csv"))
    assert [c.spec.contract_code for c in chain] == [
        "F_AKBNK0224",
        "F_THYAO0224",
        "F_THYAO0324",
    ]
    thy = chain[1]
    assert isinstance(thy, FuturesContractBars)
    assert thy.spec == FuturesContractSpec(
        "F_THYAO0224", "THYAO", date(2024, 2, 29), multiplier=100.0, currency="TRY"
    )
    assert thy.df.index.name == "Date"
    assert thy.df.index.is_monotonic_increasing
    assert list(thy.df.columns[:4]) == ["Close", "Settlement", "Volume", "OpenInterest"]
    assert np.isnan(thy.df["Volume"].iloc[1])  # blank volume stays missing
    assert all(dt == dt.normalize() for dt in thy.df.index)


def test_underlying_filter_and_contract_filter(tmp_path: Path) -> None:
    path = _two_contracts(tmp_path / "all.csv")
    chain = load_contracts(path, underlying="thyao")
    assert {c.spec.underlying for c in chain} == {"THYAO"}
    chosen = load_contracts(path, contracts=["F_THYAO0324"])
    assert [c.spec.contract_code for c in chosen] == ["F_THYAO0324"]
    with pytest.raises(ContractDataError, match="unknown contract"):
        load_contracts(path, contracts=["F_NOPE"])
    with pytest.raises(ContractDataError, match="underlying"):
        load_contracts(path, underlying="GARAN")


def test_directory_mode_uses_file_stem_when_contract_missing(tmp_path: Path) -> None:
    header = "Date,Underlying,Expiry,Close,Settlement,Volume,OpenInterest"
    _write(tmp_path / "F_THYAO0224.csv", ["2024-01-02,THYAO,2024-02-29,99,98,1,2"], header)
    _write(tmp_path / "F_THYAO0324.csv", ["2024-01-02,THYAO,2024-03-29,101,100,1,2"], header)
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    chain = load_contracts(tmp_path)
    assert [c.spec.contract_code for c in chain] == ["F_THYAO0224", "F_THYAO0324"]


def test_directory_mode_with_contract_column(tmp_path: Path) -> None:
    _two_contracts(tmp_path / "a.csv")
    chain = load_contracts(tmp_path, underlying="THYAO")
    assert len(chain) == 2


def test_single_file_requires_contract_column(tmp_path: Path) -> None:
    header = "Date,Underlying,Expiry,Close,Settlement,Volume,OpenInterest"
    path = _write(tmp_path / "x.csv", ["2024-01-02,THYAO,2024-02-29,99,98,1,2"], header)
    with pytest.raises(ContractDataError, match="Contract"):
        load_contracts(path)


def test_empty_directory_and_missing_path(tmp_path: Path) -> None:
    with pytest.raises(ContractDataError):
        load_contracts(tmp_path)
    with pytest.raises(ContractDataError):
        load_contracts(tmp_path / "missing.csv")


def test_missing_required_column(tmp_path: Path) -> None:
    header = "Date,Contract,Underlying,Close,Settlement,Volume,OpenInterest"
    path = _write(tmp_path / "x.csv", ["2024-01-02,F,THYAO,99,98,1,2"], header)
    with pytest.raises(ContractDataError, match="Expiry"):
        load_contracts(path)


def test_strict_iso_dates_and_custom_format(tmp_path: Path) -> None:
    bad = _write(
        tmp_path / "bad.csv", ["02.01.2024,F,THYAO,29.02.2024,99,98,1,2"]
    )
    with pytest.raises(ContractDataError, match="ISO"):
        load_contracts(bad)
    ok = load_contracts(bad, date_format="%d.%m.%Y")
    assert ok[0].spec.expiry == date(2024, 2, 29)
    unpadded = _write(tmp_path / "u.csv", ["2024-1-2,F,THYAO,2024-02-29,99,98,1,2"])
    with pytest.raises(ContractDataError, match="ISO"):
        load_contracts(unpadded)
    with pytest.raises(ContractDataError, match="does not match"):
        load_contracts(_write(tmp_path / "m.csv", ["2024-01-02,F,THYAO,2024-02-29,9,9,1,2"]), date_format="%d/%m/%Y")


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        (
            [
                "2024-01-02,F,THYAO,2024-02-29,99,98,1,2",
                "2024-01-02,F,THYAO,2024-02-29,99,98,1,2",
            ],
            "duplicate date",
        ),
        (["2024-01-02,F,THYAO,2024-02-29,0,98,1,2"], "non-positive"),
        (["2024-01-02,F,THYAO,2024-02-29,99,-1,1,2"], "non-positive"),
        (
            [
                "2024-01-02,F,THYAO,2024-02-29,99,98,1,2",
                "2024-01-03,F,THYAO,2024-03-29,99,98,1,2",
            ],
            "Expiry varies",
        ),
        (["2024-01-02,F,THYAO,2024-02-29,abc,98,1,2"], "non-numeric"),
        (["2024-01-02,F,THYAO,2024-02-29,99,98,-5,2"], "negative"),
    ],
)
def test_invalid_rows_are_rejected(tmp_path: Path, rows: list[str], match: str) -> None:
    with pytest.raises(ContractDataError, match=match):
        load_contracts(_write(tmp_path / "x.csv", rows))


def test_multiplier_and_currency_optional_columns(tmp_path: Path) -> None:
    header = HEADER + ",Multiplier,Currency,Open,High,Low"
    path = _write(
        tmp_path / "x.csv",
        [
            "2024-01-02,F,THYAO,2024-02-29,99,98,1,2,10,TRY,98,100,97",
            "2024-01-03,F,THYAO,2024-02-29,99,98,1,2,10,TRY,98,100,97",
        ],
        header,
    )
    (bars,) = load_contracts(path)
    assert bars.spec.multiplier == 10.0
    assert {"Open", "High", "Low"} <= set(bars.df.columns)
    varying = _write(
        tmp_path / "v.csv",
        [
            "2024-01-02,F,THYAO,2024-02-29,99,98,1,2,10,TRY,98,100,97",
            "2024-01-03,F,THYAO,2024-02-29,99,98,1,2,100,TRY,98,100,97",
        ],
        header,
    )
    with pytest.raises(ContractDataError, match="Multiplier varies"):
        load_contracts(varying)


def test_duplicate_underlying_expiry_requires_disambiguation(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "x.csv",
        [
            "2024-01-02,F_THYAO0224,THYAO,2024-02-29,99,98,1,2",
            "2024-01-02,F_THYAO0224N1,THYAO,2024-02-29,99,98,1,2",
        ],
    )
    with pytest.raises(ContractDataError, match="contracts="):
        load_contracts(path)
    (only,) = load_contracts(path, contracts=["F_THYAO0224N1"])
    assert only.spec.contract_code == "F_THYAO0224N1"


def test_bars_dataclass_identity_semantics(tmp_path: Path) -> None:
    (a,) = load_contracts(_write(tmp_path / "x.csv", ["2024-01-02,F,THYAO,2024-02-29,99,98,1,2"]))
    (b,) = load_contracts(_write(tmp_path / "y.csv", ["2024-01-02,F,THYAO,2024-02-29,99,98,1,2"]))
    assert a is not b
    assert a != b  # eq=False: identity comparison, safe with DataFrame fields
