"""Unit tests for continuous futures construction, roll rules, and adjustment."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from bist_hurst_regime.viop import (
    ContinuousContract,
    ContractDataError,
    FuturesContractBars,
    FuturesContractSpec,
    MissingRollOverlapError,
    NonPositivePriceError,
    RollRule,
    SyntheticViop,
    UnadjustedRollError,
    build_continuous,
    continuous_log_returns,
    generate_synthetic_viop,
)

DATES = pd.bdate_range("2024-01-01", periods=40)


def _bars(
    code: str,
    expiry_idx: int,
    price: np.ndarray,
    *,
    dates: pd.DatetimeIndex | None = None,
    volume: np.ndarray | None = None,
    oi: np.ndarray | None = None,
    underlying: str = "THYAO",
    expiry: date | None = None,
) -> FuturesContractBars:
    idx = DATES if dates is None else dates
    n = len(idx)
    df = pd.DataFrame(
        {
            "Close": price,
            "Settlement": price,
            "Volume": np.full(n, np.nan) if volume is None else volume,
            "OpenInterest": np.full(n, np.nan) if oi is None else oi,
        },
        index=pd.DatetimeIndex(idx, name="Date"),
    )
    spec = FuturesContractSpec(
        code, underlying, expiry or DATES[expiry_idx].date()
    )
    return FuturesContractBars(spec, df)


def _two_leg_chain() -> tuple[FuturesContractBars, FuturesContractBars]:
    i = np.arange(len(DATES), dtype=np.float64)
    a = _bars("A", 29, 100.0 + i)
    b = _bars("B", 39, 110.0 + 0.5 * i)
    return a, b


def _own_returns(chain: tuple[FuturesContractBars, ...] | list[FuturesContractBars]) -> dict[str, pd.Series]:
    return {c.spec.contract_code: np.log(c.df["Settlement"]).diff() for c in chain}


@pytest.fixture(scope="module")
def synth_ratio() -> dict[float, SyntheticViop]:
    return {c: generate_synthetic_viop(carry=c, seed=7) for c in (0.40, -0.40, -0.90)}


def _assert_within_contract_identity(
    syn: SyntheticViop, cc: ContinuousContract
) -> None:
    rets = continuous_log_returns(cc)
    own = _own_returns(syn.contracts)
    contract = cc.df["Contract"]
    checked = 0
    for t in rets.index:
        prev = contract.shift(1)[t]
        if prev == contract[t]:
            assert abs(rets[t] - own[contract[t]][t]) < 1e-12
            checked += 1
    assert checked > 0.9 * len(rets)


@pytest.mark.parametrize("kind", ["days_before_expiry", "volume_oi_crossover"])
@pytest.mark.parametrize("carry", [0.40, -0.40])
def test_ratio_returns_equal_held_contract_returns_every_bar(
    synth_ratio: dict[float, SyntheticViop], kind: str, carry: float
) -> None:
    syn = synth_ratio[carry]
    cc = build_continuous(syn.contracts, rule=RollRule(kind=kind))  # type: ignore[arg-type]
    assert len(cc.rolls) >= 20
    _assert_within_contract_identity(syn, cc)
    # first bar after each roll equals the *incoming* contract's own return as well
    rets = continuous_log_returns(cc)
    own = _own_returns(syn.contracts)
    for ev in cc.rolls:
        pos = cc.df.index.searchsorted(pd.Timestamp(ev.roll_date), side="right")
        t = cc.df.index[pos]
        assert abs(rets[t] - own[ev.to_contract][t]) < 1e-12


@pytest.mark.parametrize("kind", ["days_before_expiry", "volume_oi_crossover"])
def test_difference_matches_price_changes_and_none_differs_only_at_rolls(
    synth_ratio: dict[float, SyntheticViop], kind: str
) -> None:
    syn = synth_ratio[0.40]
    rule = RollRule(kind=kind)  # type: ignore[arg-type]
    diff = build_continuous(syn.contracts, rule=rule, adjustment="difference")
    raw_changes = diff.df["RawClose"].diff()
    same = diff.df["Contract"] == diff.df["Contract"].shift(1)
    assert np.allclose(diff.df["Close"].diff()[same], raw_changes[same], atol=1e-10)
    assert continuous_log_returns(diff).notna().all()

    none = build_continuous(syn.contracts, rule=rule, adjustment="none")
    assert (none.df["Close"] == none.df["RawClose"]).all()
    assert len(none.rolls) >= 1
    with pytest.raises(UnadjustedRollError):
        continuous_log_returns(none)
    ratio = build_continuous(syn.contracts, rule=rule)
    ratio_r = np.diff(np.log(ratio.df["Close"].to_numpy()))
    none_r = np.diff(np.log(none.df["Close"].to_numpy()))
    differs = ~np.isclose(ratio_r, none_r, atol=1e-12)
    first_after_roll = {
        ratio.df.index.searchsorted(pd.Timestamp(e.roll_date), side="right") - 1
        for e in ratio.rolls
    }
    assert set(np.flatnonzero(differs)) == first_after_roll


def test_backwardation_difference_adjustment_goes_non_positive(
    synth_ratio: dict[float, SyntheticViop],
) -> None:
    syn = synth_ratio[-0.90]
    cc = build_continuous(syn.contracts, adjustment="difference")
    assert cc.df["Close"].min() <= 0.0
    assert "non_positive_adjusted_price" in cc.warnings
    with pytest.raises(NonPositivePriceError):
        continuous_log_returns(cc)
    ratio = build_continuous(syn.contracts, adjustment="ratio")
    assert (continuous_log_returns(ratio).abs() < 1.0).all()
    _assert_within_contract_identity(syn, ratio)


def test_exact_roll_convention_on_hand_built_chain() -> None:
    a, b = _two_leg_chain()
    cc = build_continuous([b, a])  # input order irrelevant, sorted by expiry
    (roll,) = cc.rolls
    # expiry idx 29, k=2 -> roll date idx 27; its close belongs to the OUTGOING contract
    assert roll.roll_date == DATES[27].date()
    assert (roll.from_contract, roll.to_contract) == ("A", "B")
    assert roll.reason == "days_before_expiry"
    assert roll.from_price == 127.0
    assert roll.to_price == 110.0 + 13.5
    assert roll.ratio_factor == pytest.approx(123.5 / 127.0)
    assert roll.diff_offset == pytest.approx(-3.5)
    assert cc.df.loc[DATES[27], "Contract"] == "A"
    assert cc.df.loc[DATES[28], "Contract"] == "B"
    assert cc.df.loc[DATES[27], "RawClose"] == 127.0
    assert cc.df.loc[DATES[27], "Close"] == pytest.approx(123.5)  # continuous at the roll
    assert cc.df.loc[DATES[0], "Close"] == pytest.approx(100.0 * 123.5 / 127.0)
    assert cc.df.loc[DATES[39], "Close"] == 110.0 + 19.5  # latest contract unadjusted
    assert list(cc.df.columns) == [
        "Close",
        "RawClose",
        "Contract",
        "Expiry",
        "DaysToExpiry",
        "Volume",
        "OpenInterest",
    ]
    assert cc.df.loc[DATES[27], "DaysToExpiry"] == (DATES[29] - DATES[27]).days
    diff = build_continuous([a, b], adjustment="difference")
    assert diff.df.loc[DATES[0], "Close"] == pytest.approx(100.0 - 3.5)
    assert len(cc.df) == 40


def test_adjustments_compound_over_all_later_rolls() -> None:
    i = np.arange(len(DATES), dtype=np.float64)
    a = _bars("A", 19, 100.0 + 0 * i)
    b = _bars("B", 29, 120.0 + 0 * i)
    c = _bars("C", 39, 150.0 + 0 * i)
    cc = build_continuous([a, b, c])
    assert [r.reason for r in cc.rolls] == ["days_before_expiry"] * 2
    assert cc.df["Close"].iloc[0] == pytest.approx(150.0)  # 100 * (120/100) * (150/120)
    assert cc.df["Close"].iloc[-1] == pytest.approx(150.0)
    diff = build_continuous([a, b, c], adjustment="difference")
    assert diff.df["Close"].iloc[0] == pytest.approx(150.0)


def test_data_ending_before_expiry_creates_no_phantom_roll() -> None:
    a, b = _two_leg_chain()
    # last observed date idx 24, expiry idx 29 -> b = 5 business days > k = 2: no roll yet
    short = [
        FuturesContractBars(c.spec, c.df.iloc[:25]) for c in (a, b)
    ]
    cc = build_continuous(short)
    assert cc.rolls == ()
    assert set(cc.df["Contract"]) == {"A"}
    assert len(cc.df) == 25
    # b == k: roll lands on the last observed date
    edge = build_continuous([FuturesContractBars(c.spec, c.df.iloc[:28]) for c in (a, b)])
    assert [r.roll_date for r in edge.rolls] == [DATES[27].date()]
    # b = 3 > k: still no roll
    none_yet = build_continuous([FuturesContractBars(c.spec, c.df.iloc[:27]) for c in (a, b)])
    assert none_yet.rolls == ()


def test_larger_roll_days_and_single_contract() -> None:
    a, b = _two_leg_chain()
    cc = build_continuous([a, b], rule=RollRule(roll_days_before_expiry=5))
    assert cc.rolls[0].roll_date == DATES[24].date()
    solo = build_continuous([a])
    assert solo.rolls == ()
    assert len(solo.df) == 40 or len(solo.df) == 30  # bars after expiry are ignored
    assert len(solo.df) == 30
    assert any("after expiry" in w for w in solo.warnings)
    assert len(continuous_log_returns(solo)) == 29


def test_expiry_fallback_when_no_common_date_before_target() -> None:
    i = np.arange(len(DATES), dtype=np.float64)
    a = _bars("A", 29, 100.0 + i)
    late_dates = DATES[28:]
    b = _bars("B", 39, 110.0 + 0 * np.arange(len(late_dates), dtype=np.float64), dates=late_dates, expiry=DATES[39].date())
    cc = build_continuous([a, b])
    (roll,) = cc.rolls
    assert roll.reason == "expiry_fallback"
    assert roll.roll_date == DATES[28].date()  # first common date in (target, expiry]
    assert roll.from_contract == "A"


def _crossover_chain(front_vol: list[float], next_vol: list[float]) -> list[FuturesContractBars]:
    i = np.arange(len(DATES), dtype=np.float64)
    fv = np.full(len(DATES), 1000.0)
    nv = np.full(len(DATES), 10.0)
    for pos, v in enumerate(front_vol):
        fv[10 + pos] = v
    for pos, v in enumerate(next_vol):
        nv[10 + pos] = v
    a = _bars("A", 29, 100.0 + i, volume=fv, oi=np.full(len(DATES), 1000.0))
    b = _bars("B", 39, 110.0 + i, volume=nv, oi=np.full(len(DATES), 10.0))
    return [a, b]


def test_crossover_executes_strictly_after_signal_and_never_reverses() -> None:
    # next volume exceeds front at idx 12 (signal), then front exceeds again (no reversal)
    chain = _crossover_chain([1000, 1000, 50, 2000, 2000], [10, 10, 80, 10, 10])
    rule = RollRule(kind="volume_oi_crossover", crossover_metric="volume")
    cc = build_continuous(chain, rule=rule)
    (roll,) = cc.rolls
    assert roll.reason == "volume_crossover"
    assert roll.roll_date == DATES[13].date()  # signal at idx 12 -> execute idx 13
    assert set(cc.df.loc[DATES[:14], "Contract"]) == {"A"}
    assert set(cc.df.loc[DATES[14:], "Contract"]) == {"B"}


def test_crossover_ties_and_nan_do_not_trigger_and_fall_back_to_days_rule() -> None:
    chain = _crossover_chain([1000, 1000, 80], [10, 10, 80])  # tie at idx 12
    rule = RollRule(kind="volume_oi_crossover", crossover_metric="volume")
    cc = build_continuous(chain, rule=rule)
    assert [r.reason for r in cc.rolls] == ["days_before_expiry"]
    assert cc.rolls[0].roll_date == DATES[27].date()
    nan_chain = _crossover_chain([float("nan")], [5000.0])
    cc_nan = build_continuous(nan_chain, rule=rule)
    assert cc_nan.rolls[0].reason == "days_before_expiry"


def test_crossover_open_interest_and_either_metric() -> None:
    i = np.arange(len(DATES), dtype=np.float64)
    oi_a = np.full(len(DATES), 1000.0)
    oi_b = np.full(len(DATES), 10.0)
    oi_b[15:] = 2000.0
    a = _bars("A", 29, 100.0 + i, volume=np.full(len(DATES), 100.0), oi=oi_a)
    b = _bars("B", 39, 110.0 + i, volume=np.full(len(DATES), 5.0), oi=oi_b)
    for metric, reason, expected in (
        ("open_interest", "oi_crossover", 16),
        ("either", "oi_crossover", 16),
    ):
        rule = RollRule(kind="volume_oi_crossover", crossover_metric=metric)  # type: ignore[arg-type]
        cc = build_continuous([a, b], rule=rule)
        assert cc.rolls[0].reason == reason
        assert cc.rolls[0].roll_date == DATES[expected].date()
    vol_only = build_continuous(
        [a, b], rule=RollRule(kind="volume_oi_crossover", crossover_metric="volume")
    )
    assert vol_only.rolls[0].reason == "days_before_expiry"


def test_crossover_never_rolls_after_deadline() -> None:
    chain = _crossover_chain([1000] * 20, [10] * 20)
    chain[1].df.loc[DATES[28], "Volume"] = 1e9  # signal on idx 28, deadline idx 27
    rule = RollRule(kind="volume_oi_crossover", crossover_metric="volume")
    cc = build_continuous(chain, rule=rule)
    assert cc.rolls[0].roll_date == DATES[27].date()
    assert cc.rolls[0].reason == "days_before_expiry"


def test_missing_overlap_poisons_earlier_prices_and_returns_raise() -> None:
    i = np.arange(len(DATES), dtype=np.float64)
    a = _bars("A", 29, 100.0 + i)
    late = DATES[35:]
    b = _bars("B", 39, 110.0 + 0 * np.arange(len(late), dtype=np.float64), dates=late, expiry=DATES[39].date())
    cc = build_continuous([a, b])
    (roll,) = cc.rolls
    assert roll.reason == "missing_overlap"
    assert np.isnan(roll.ratio_factor) and np.isnan(roll.diff_offset)
    assert cc.df.loc[cc.df["Contract"] == "A", "Close"].isna().all()
    assert cc.df.loc[cc.df["Contract"] == "B", "Close"].notna().all()
    assert any("missing_roll_overlap" in w for w in cc.warnings)
    with pytest.raises(MissingRollOverlapError):
        continuous_log_returns(cc)
    diff = build_continuous([a, b], adjustment="difference")
    assert diff.df.loc[diff.df["Contract"] == "A", "Close"].isna().all()


def test_price_field_close_and_input_validation() -> None:
    a, b = _two_leg_chain()
    b_close = b.df.copy()
    b_close["Close"] = b_close["Close"] * 1.01
    b2 = FuturesContractBars(b.spec, b_close)
    cc = build_continuous([a, b2], price_field="Close")
    assert cc.price_field == "Close"
    assert cc.rolls[0].to_price == pytest.approx(1.01 * 123.5)
    with pytest.raises(ContractDataError):
        build_continuous([])
    with pytest.raises(ContractDataError, match="underlyings"):
        build_continuous([a, _bars("X", 39, np.full(40, 5.0), underlying="AKBNK")])
    with pytest.raises(ContractDataError, match="duplicate contract codes"):
        build_continuous([a, a])
    with pytest.raises(ValueError):
        build_continuous([a], adjustment="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RollRule(roll_days_before_expiry=-1)
    with pytest.raises(ValueError):
        RollRule(kind="nope")  # type: ignore[arg-type]
    bad = a.df.copy()
    bad.loc[DATES[3], "Settlement"] = -1.0
    with pytest.raises(ContractDataError, match="non-positive"):
        build_continuous([FuturesContractBars(a.spec, bad)])


def test_nan_price_rows_are_skipped() -> None:
    a, b = _two_leg_chain()
    holed = a.df.copy()
    holed.loc[DATES[5], "Settlement"] = np.nan
    cc = build_continuous([FuturesContractBars(a.spec, holed), b])
    assert DATES[5] not in cc.df.index
    assert len(continuous_log_returns(cc)) == len(cc.df) - 1
