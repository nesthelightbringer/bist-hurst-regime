"""Adversarial falsification of the v0.2.0 VİOP continuous contracts, DQ gate and divergence test.

Written from the Claude Opus 5.6 blueprint (Sections 0, 1, 2, 4) ONLY. All reference values (held
contract, expected roll dates, return identities, paired bootstrap) are recomputed here by an
independent, naive implementation. Never loosen a tolerance to make code pass -- report the bug to the
module owner instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bist_hurst_regime.core.dfa import dfa1
from bist_hurst_regime.core.null import default_min_scale
from bist_hurst_regime.viop.continuous import (
    MissingRollOverlapError,
    NonPositivePriceError,
    RollRule,
    UnadjustedRollError,
    build_continuous,
    continuous_log_returns,
)
from bist_hurst_regime.viop.contracts import ContractDataError, load_contracts
from bist_hurst_regime.viop.divergence import (
    estimate_divergence,
    paired_block_bootstrap_delta,
)
from bist_hurst_regime.viop.quality import assess_viop_quality
from bist_hurst_regime.viop.synthetic import generate_synthetic_viop

DAYS_RULE = RollRule(kind="days_before_expiry", roll_days_before_expiry=2)
CROSS_EITHER = RollRule(kind="volume_oi_crossover", roll_days_before_expiry=2, crossover_metric="either")
CROSS_VOL = RollRule(kind="volume_oi_crossover", roll_days_before_expiry=2, crossover_metric="volume")
CROSS_OI = RollRule(kind="volume_oi_crossover", roll_days_before_expiry=2, crossover_metric="open_interest")

# --------------------------------------------------------------------------------------
# Independent synthetic world: spot + monthly single-stock futures, last-weekday expiries
# --------------------------------------------------------------------------------------


def _last_weekday(year: int, month: int) -> pd.Timestamp:
    d = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    while d.weekday() >= 5:
        d -= pd.Timedelta(days=1)
    return d.normalize()


@dataclass
class World:
    path: Path
    spot: pd.Series
    expiries: list[pd.Timestamp]
    codes: list[str]
    cal: pd.DatetimeIndex
    bars: dict[str, pd.DataFrame]  # code -> frame indexed by date (Close, Settlement, Volume, OpenInterest)

    def bd_before_expiry(self, k: int, n: int) -> pd.Timestamp:
        """Calendar date n trading days before contract k's expiry (n=0 -> expiry)."""
        return self.cal[self.cal.get_loc(self.expiries[k]) - n]  # type: ignore[no-any-return,operator]

    def chain(self, **kw: object):  # type: ignore[no-untyped-def]
        return load_contracts(self.path, **kw)  # type: ignore[arg-type]


def make_world(
    tmp_path: Path,
    *,
    n_contracts: int = 8,
    first_month: int = 1,
    year: int = 2024,
    carry: float = 0.40,
    sigma: float = 0.02,
    noise: float = 0.001,
    seed: int = 7,
    cross_vol: dict[int, int] | None = None,
    cross_oi: dict[int, int] | None = None,
    start_after: dict[int, pd.Timestamp] | None = None,
    zero_liquidity: set[int] | None = None,
    end: pd.Timestamp | None = None,
    name: str = "chain.csv",
) -> World:
    rng = np.random.default_rng(seed)
    expiries: list[pd.Timestamp] = []
    y, mth = year, first_month
    for _ in range(n_contracts):
        expiries.append(_last_weekday(y, mth))
        mth += 1
        if mth == 13:
            y, mth = y + 1, 1
    start = pd.Timestamp(year=year, month=first_month, day=2)
    while start.weekday() >= 5:
        start += pd.Timedelta(days=1)
    cal = pd.bdate_range(start, expiries[-1])
    if end is not None:
        cal = cal[cal <= end]
    spot = pd.Series(100.0 * np.exp(np.cumsum(sigma * rng.standard_normal(len(cal)))), index=cal, name="Close")

    codes = [f"F_{e:%Y%m}" for e in expiries]
    rows: list[pd.DataFrame] = []
    bars: dict[str, pd.DataFrame] = {}
    for k, (code, exp) in enumerate(zip(codes, expiries, strict=True)):
        lo = expiries[k - 3] + pd.Timedelta(days=1) if k >= 3 else start
        if start_after and k in start_after:
            lo = start_after[k]
        dates = cal[(cal >= lo) & (cal <= exp)]
        if len(dates) == 0:
            continue
        days_left = np.array([(exp - d).days for d in dates], dtype=float)
        fut = spot.loc[dates].to_numpy() * np.exp(carry * days_left / 365.0 + noise * rng.standard_normal(len(dates)))
        close = fut * (1.0 + 0.002 * rng.uniform(-1, 1, len(dates)))
        rank = np.array([sum(1 for j in range(k) if expiries[j] >= d) for d in dates])
        vol = (10_000.0 / 3.0 ** rank) * (1.0 + 0.01 * rng.uniform(0, 1, len(dates)))
        oi = (50_000.0 / 3.0 ** rank) * (1.0 + 0.01 * rng.uniform(0, 1, len(dates)))
        if zero_liquidity and k in zero_liquidity:
            vol[:] = 0.0
            oi[:] = 0.0
        df = pd.DataFrame({"Close": close, "Settlement": fut, "Volume": vol, "OpenInterest": oi}, index=dates)
        bars[code] = df
    # crossover overrides: contract k+1 beats contract k from `n` trading days before k's expiry
    for table, col, base in ((cross_vol, "Volume", 20_000.0), (cross_oi, "OpenInterest", 1_000_000.0)):
        for k, n in (table or {}).items():
            s_idx = cal.get_loc(expiries[k]) - n  # type: ignore[operator]
            nxt = bars[codes[k + 1]]
            sel = nxt.index >= cal[s_idx]
            nxt.loc[sel, col] = base * (k + 2)  # strictly above any earlier overridden front
    for code, df in bars.items():
        k = codes.index(code)
        out = df.copy()
        out.index.name = "Date"
        out = out.reset_index()
        out.insert(1, "Contract", code)
        out.insert(2, "Underlying", "THYAO")
        out.insert(3, "Expiry", f"{expiries[k]:%Y-%m-%d}")
        out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
        rows.append(out)
    path = tmp_path / name
    pd.concat(rows, ignore_index=True).to_csv(path, index=False)
    return World(path=path, spot=spot, expiries=expiries, codes=codes, cal=cal, bars=bars)


def _rolls_expected_days(w: World, k_roll: int = 2) -> list[pd.Timestamp]:
    return [w.bd_before_expiry(k, k_roll) for k in range(len(w.codes) - 1)]


# --------------------------------------------------------------------------------------
# Return identity: continuous returns == the held contract's own returns on EVERY bar
# --------------------------------------------------------------------------------------


def _assert_return_identity(w: World, cc, field: str = "Settlement") -> None:  # type: ignore[no-untyped-def]
    df = cc.df
    idx = pd.DatetimeIndex(df.index)
    close = df["Close"].to_numpy(dtype=float)
    n_rolls_seen = 0
    for t in range(1, len(df)):
        code = df["Contract"].iloc[t]
        b = w.bars[code][field]
        assert idx[t] in b.index and idx[t - 1] in b.index, f"held contract {code} lacks bars at {idx[t - 1]:%F}/{idx[t]:%F}"
        want = math.log(b.loc[idx[t]] / b.loc[idx[t - 1]])
        got = math.log(close[t] / close[t - 1])
        assert got == pytest.approx(want, abs=1e-12), f"bar {idx[t]:%F} contract {code}"
        assert df["RawClose"].iloc[t] == pytest.approx(b.loc[idx[t]], rel=1e-12)
        if df["Contract"].iloc[t] != df["Contract"].iloc[t - 1]:
            n_rolls_seen += 1
    # a roll executed ON the last bar (b == k) is an event but has no visible switch yet
    on_last_bar = sum(1 for r_ in cc.rolls if pd.Timestamp(r_.roll_date) == idx[-1])
    assert n_rolls_seen == len(cc.rolls) - on_last_bar
    r = continuous_log_returns(cc)
    np.testing.assert_allclose(np.asarray(r, dtype=float), np.diff(np.log(close)), atol=1e-12)
    assert len(r) == len(df) - 1


@pytest.mark.parametrize("carry", [0.40, -0.40])
@pytest.mark.parametrize("rule", [DAYS_RULE, CROSS_EITHER], ids=["days", "crossover"])
@pytest.mark.parametrize("field", ["Settlement", "Close"])
def test_ratio_return_identity_every_bar_and_roll(tmp_path: Path, carry: float, rule: RollRule, field: str) -> None:
    cross = {0: 9, 1: 4, 2: 6, 3: 3, 4: 12, 5: 5}  # varied crossover dates, rolls land well before the deadline
    w = make_world(tmp_path, carry=carry, cross_vol=cross, name=f"c_{carry}_{rule.kind}_{field}.csv")
    cc = build_continuous(w.chain(), rule=rule, adjustment="ratio", price_field=field)  # type: ignore[arg-type]
    assert len(cc.rolls) == len(w.codes) - 1
    _assert_return_identity(w, cc, field)


@pytest.mark.parametrize("carry", [0.40, -0.40])
def test_difference_price_change_identity_every_bar(tmp_path: Path, carry: float) -> None:
    w = make_world(tmp_path, carry=carry, name=f"d_{carry}.csv")
    cc = build_continuous(w.chain(), rule=DAYS_RULE, adjustment="difference")
    df, idx = cc.df, pd.DatetimeIndex(cc.df.index)
    for t in range(1, len(df)):
        b = w.bars[df["Contract"].iloc[t]]["Settlement"]
        assert df["Close"].iloc[t] - df["Close"].iloc[t - 1] == pytest.approx(
            b.loc[idx[t]] - b.loc[idx[t - 1]], abs=1e-9
        )
    # last contract's prices are unadjusted; ratio returns exist (all prices positive here)
    assert df["Close"].iloc[-1] == pytest.approx(df["RawClose"].iloc[-1], rel=1e-12)
    assert np.all(np.isfinite(continuous_log_returns(cc)))


def test_none_adjustment_differs_at_rolls_only_and_log_returns_refuse(tmp_path: Path) -> None:
    w = make_world(tmp_path, carry=0.40)
    cc = build_continuous(w.chain(), rule=DAYS_RULE, adjustment="none")
    df = cc.df
    np.testing.assert_allclose(df["Close"].to_numpy(), df["RawClose"].to_numpy(), rtol=1e-12)
    idx = pd.DatetimeIndex(df.index)
    roll_bars = set()
    for t in range(1, len(df)):
        code = df["Contract"].iloc[t]
        want = math.log(w.bars[code]["Settlement"].loc[idx[t]] / w.bars[code]["Settlement"].loc[idx[t - 1]])
        got = math.log(df["Close"].iloc[t] / df["Close"].iloc[t - 1])
        if code != df["Contract"].iloc[t - 1]:
            roll_bars.add(t)
            assert abs(got - want) > 0.01  # unadjusted carry jump (~3%) is visible
        else:
            assert got == pytest.approx(want, abs=1e-12)
    assert len(roll_bars) == len(cc.rolls) >= 1
    with pytest.raises(UnadjustedRollError):
        continuous_log_returns(cc)


def test_none_adjustment_with_zero_rolls_is_allowed(tmp_path: Path) -> None:
    w = make_world(tmp_path, n_contracts=1)
    cc = build_continuous(w.chain(), rule=DAYS_RULE, adjustment="none")
    assert cc.rolls == ()
    assert len(continuous_log_returns(cc)) == len(cc.df) - 1


def test_difference_adjustment_backwardation_goes_nonpositive(tmp_path: Path) -> None:
    kw = dict(n_contracts=24, carry=-0.90, sigma=0.002, noise=0.0)
    w = make_world(tmp_path, name="bw.csv", **kw)  # type: ignore[arg-type]
    chain = w.chain()
    cc_diff = build_continuous(chain, rule=DAYS_RULE, adjustment="difference")
    with pytest.raises(NonPositivePriceError):
        continuous_log_returns(cc_diff)
    # ratio adjustment stays strictly positive on the very same chain
    cc_ratio = build_continuous(chain, rule=DAYS_RULE, adjustment="ratio")
    assert np.all(cc_ratio.df["Close"].to_numpy() > 0)
    assert np.all(np.isfinite(continuous_log_returns(cc_ratio)))


def test_difference_adjustment_contango_stays_positive(tmp_path: Path) -> None:
    w = make_world(tmp_path, n_contracts=24, carry=0.40, sigma=0.002, noise=0.0)
    cc = build_continuous(w.chain(), rule=DAYS_RULE, adjustment="difference")
    assert cc.df["Close"].min() > 0
    assert np.all(np.isfinite(continuous_log_returns(cc)))


# --------------------------------------------------------------------------------------
# Roll schedule: days rule, truncated data, crossover semantics
# --------------------------------------------------------------------------------------


def test_days_rule_roll_dates_contracts_and_reasons(tmp_path: Path) -> None:
    w = make_world(tmp_path)
    cc = build_continuous(w.chain(), rule=DAYS_RULE)
    want = _rolls_expected_days(w)
    assert [pd.Timestamp(r.roll_date) for r in cc.rolls] == want
    assert [r.from_contract for r in cc.rolls] == w.codes[:-1]
    assert [r.to_contract for r in cc.rolls] == w.codes[1:]
    assert all(r.reason == "days_before_expiry" for r in cc.rolls)
    # held contract per date derived independently from the expected roll dates
    idx = pd.DatetimeIndex(cc.df.index)
    for t, d in enumerate(idx):
        k = sum(1 for rd in want if d > rd)
        assert cc.df["Contract"].iloc[t] == w.codes[k], f"{d:%F}"
    # roll-date close belongs to the OUTGOING contract; factors use that date's prices
    for r in cc.rolls:
        out = w.bars[r.from_contract]["Settlement"].loc[pd.Timestamp(r.roll_date)]
        inc = w.bars[r.to_contract]["Settlement"].loc[pd.Timestamp(r.roll_date)]
        assert r.from_price == pytest.approx(out, rel=1e-12)
        assert r.to_price == pytest.approx(inc, rel=1e-12)
        assert r.ratio_factor == pytest.approx(inc / out, rel=1e-12)
        assert r.diff_offset == pytest.approx(inc - out, abs=1e-10)
    assert cc.df["Contract"].iloc[-1] == w.codes[-1]
    assert pd.Timestamp(cc.df.index[-1]) == w.expiries[-1]


def test_last_contract_without_successor_is_held_to_expiry(tmp_path: Path) -> None:
    w = make_world(tmp_path, n_contracts=3)
    cc = build_continuous(w.chain(), rule=DAYS_RULE)
    assert len(cc.rolls) == 2
    assert cc.df["Contract"].iloc[-1] == w.codes[-1]
    assert pd.Timestamp(cc.df.index[-1]) == w.expiries[2]


@pytest.mark.parametrize("b", [6, 4, 3, 2, 1, 0])
def test_truncated_data_before_expiry_creates_no_phantom_roll(tmp_path: Path, b: int) -> None:
    probe = make_world(tmp_path, n_contracts=4, name="probe.csv")
    end = probe.bd_before_expiry(2, b)  # data stops b trading days before the 3rd expiry
    w = make_world(tmp_path, n_contracts=4, end=end, name=f"trunc{b}.csv")
    cc = build_continuous(w.chain(), rule=DAYS_RULE)
    third_roll_date = probe.bd_before_expiry(2, 2)
    rolls = [pd.Timestamp(r.roll_date) for r in cc.rolls]
    assert rolls[:2] == [probe.bd_before_expiry(0, 2), probe.bd_before_expiry(1, 2)]
    if b >= 3:
        assert len(rolls) == 2, f"phantom roll created with {b} days to expiry: {rolls}"
        assert cc.df["Contract"].iloc[-1] == w.codes[2]
    else:
        assert len(rolls) == 3
        assert rolls[2] == third_roll_date
        assert rolls[2] <= pd.Timestamp(cc.df.index[-1])
    # whatever happens, no roll may be dated after the last bar or before the previous roll
    assert all(a < c for a, c in zip(rolls, rolls[1:], strict=False))
    assert all(r <= pd.Timestamp(cc.df.index[-1]) for r in rolls)
    _assert_return_identity(w, cc)


def test_crossover_executes_strictly_after_signal_and_never_reverses(tmp_path: Path) -> None:
    cross = {1: 8, 2: 6, 3: 5}  # contract k+1 beats k from this many trading days before expiry
    w = make_world(tmp_path, n_contracts=6, cross_vol=cross)
    cc = build_continuous(w.chain(), rule=CROSS_VOL)
    by_from = {r.from_contract: r for r in cc.rolls}
    for k, n in cross.items():
        signal = w.bd_before_expiry(k, n)
        r = by_from[w.codes[k]]
        want = w.cal[w.cal.get_loc(signal) + 1]  # type: ignore[operator]
        assert pd.Timestamp(r.roll_date) == want, f"contract {k}: signal {signal:%F} must roll next bar"
        assert pd.Timestamp(r.roll_date) > signal
        assert r.reason == "volume_crossover"
    # contracts with no crossover use the days rule at the deadline
    for k in (0, 4):
        r = by_from[w.codes[k]]
        assert pd.Timestamp(r.roll_date) == w.bd_before_expiry(k, 2)
        assert r.reason == "days_before_expiry"
    seq = list(cc.df["Contract"])
    blocks = [c for i, c in enumerate(seq) if i == 0 or seq[i - 1] != c]
    assert blocks == w.codes[: len(blocks)] and len(blocks) == len(set(blocks)), "rolls must never reverse"
    _assert_return_identity(w, cc)


def test_crossover_flipflop_volume_after_signal_does_not_reverse_or_reroll(tmp_path: Path) -> None:
    w = make_world(tmp_path, n_contracts=5, cross_vol={1: 9})
    nxt = w.codes[2]
    # Flip-flop contract 2's volume AFTER the signal: below the outgoing one every other day.
    path = w.path
    df = pd.read_csv(path)
    sel = (df["Contract"] == nxt) & (pd.to_datetime(df["Date"]) > w.bd_before_expiry(1, 9))
    flip = np.where(np.arange(int(sel.sum())) % 2 == 0, 1.0, 20_000.0)
    df.loc[sel, "Volume"] = flip
    df.to_csv(path, index=False)
    cc = build_continuous(w.chain(), rule=CROSS_VOL)
    seq = list(cc.df["Contract"])
    blocks = [c for i, c in enumerate(seq) if i == 0 or seq[i - 1] != c]
    assert len(blocks) == len(set(blocks))
    assert sum(1 for r in cc.rolls if r.from_contract == w.codes[1]) == 1


def test_crossover_ties_and_nan_never_trigger(tmp_path: Path) -> None:
    w = make_world(tmp_path, n_contracts=4)
    path, nxt, front = w.path, w.codes[2], w.codes[1]
    df = pd.read_csv(path)
    dates = pd.to_datetime(df["Date"])
    tie_day = w.bd_before_expiry(1, 10)
    nan_day = w.bd_before_expiry(1, 7)
    front_vol_tie = df.loc[(df["Contract"] == front) & (dates == tie_day), "Volume"].iloc[0]
    df.loc[(df["Contract"] == nxt) & (dates == tie_day), "Volume"] = front_vol_tie  # equal -> no signal
    df.loc[(df["Contract"] == nxt) & (dates == nan_day), "Volume"] = np.nan  # NaN -> no signal
    df.loc[(df["Contract"] == nxt) & (dates == nan_day), "OpenInterest"] = np.nan
    df.to_csv(path, index=False)
    cc = build_continuous(w.chain(), rule=CROSS_EITHER)
    r = next(x for x in cc.rolls if x.from_contract == front)
    assert pd.Timestamp(r.roll_date) == w.bd_before_expiry(1, 2)
    assert r.reason == "days_before_expiry"


def test_crossover_signal_on_deadline_date_falls_back_to_days_rule(tmp_path: Path) -> None:
    w = make_world(tmp_path, n_contracts=4, cross_vol={1: 2})  # signal at close == deadline date
    cc = build_continuous(w.chain(), rule=CROSS_VOL)
    r = next(x for x in cc.rolls if x.from_contract == w.codes[1])
    assert pd.Timestamp(r.roll_date) == w.bd_before_expiry(1, 2)


def test_crossover_metric_selects_volume_vs_open_interest(tmp_path: Path) -> None:
    w = make_world(tmp_path, n_contracts=5, cross_oi={1: 6})
    signal = w.bd_before_expiry(1, 6)
    want_cross = w.cal[w.cal.get_loc(signal) + 1]  # type: ignore[operator]
    for rule, expect_cross in ((CROSS_OI, True), (CROSS_EITHER, True), (CROSS_VOL, False)):
        cc = build_continuous(w.chain(), rule=rule)
        r = next(x for x in cc.rolls if x.from_contract == w.codes[1])
        if expect_cross:
            assert pd.Timestamp(r.roll_date) == want_cross
            assert r.reason == "oi_crossover"
        else:
            assert pd.Timestamp(r.roll_date) == w.bd_before_expiry(1, 2)
            assert r.reason == "days_before_expiry"


# --------------------------------------------------------------------------------------
# Missing overlap, duplicate expiry
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("adjustment", ["ratio", "difference"])
def test_missing_overlap_never_uses_factor_one(tmp_path: Path, adjustment: str) -> None:
    probe = make_world(tmp_path, n_contracts=4, name="probe_mo.csv")
    after_jan = probe.cal[probe.cal.get_loc(probe.expiries[0]) + 1]  # type: ignore[operator]
    w = make_world(tmp_path, n_contracts=4, start_after={1: after_jan}, name=f"mo_{adjustment}.csv")
    chain = w.chain()
    cc = build_continuous(chain, rule=DAYS_RULE, adjustment=adjustment)  # type: ignore[arg-type]
    gap = [r for r in cc.rolls if r.reason == "missing_overlap"]
    assert len(gap) == 1 and gap[0].from_contract == w.codes[0]
    assert math.isnan(gap[0].ratio_factor) and math.isnan(gap[0].diff_offset)
    jan_mask = cc.df["Contract"] == w.codes[0]
    assert jan_mask.any()
    assert cc.df.loc[jan_mask, "Close"].isna().all(), "earlier adjusted prices must be NaN, not factor-1"
    assert cc.df.loc[~jan_mask, "Close"].notna().all()
    with pytest.raises(MissingRollOverlapError):
        continuous_log_returns(cc)
    rep = assess_viop_quality(chain, cc)
    assert "missing_roll_overlap" in rep.flags
    assert str(rep.level.value).lower() == "low"
    assert len(rep.missing_overlap_dates) >= 1


def test_duplicate_underlying_expiry_requires_explicit_contracts(tmp_path: Path) -> None:
    w = make_world(tmp_path, n_contracts=3, name="dup.csv")
    df = pd.read_csv(w.path)
    twin = df[df["Contract"] == w.codes[1]].copy()
    twin["Contract"] = "F_N1_" + w.codes[1][2:]
    twin[["Close", "Settlement"]] *= 1.07
    pd.concat([df, twin]).to_csv(w.path, index=False)
    with pytest.raises(ValueError):
        build_continuous(load_contracts(w.path), rule=DAYS_RULE)
    chain = load_contracts(w.path, contracts=w.codes)
    assert [c.spec.contract_code for c in chain] == w.codes
    assert len(build_continuous(chain, rule=DAYS_RULE).rolls) == 2


def test_loader_rejects_malformed_inputs(tmp_path: Path) -> None:
    w = make_world(tmp_path, n_contracts=2, name="bad.csv")
    df = pd.read_csv(w.path)
    bad = df.copy()
    bad.loc[3, "Settlement"] = -1.0
    bad.to_csv(tmp_path / "neg.csv", index=False)
    with pytest.raises(ContractDataError):
        load_contracts(tmp_path / "neg.csv")
    dup = pd.concat([df, df.iloc[[5]]])
    dup.to_csv(tmp_path / "dupdate.csv", index=False)
    with pytest.raises(ContractDataError):
        load_contracts(tmp_path / "dupdate.csv")
    nodate = df.drop(columns=["Expiry"])
    nodate.to_csv(tmp_path / "noexp.csv", index=False)
    with pytest.raises(ContractDataError):
        load_contracts(tmp_path / "noexp.csv")


# --------------------------------------------------------------------------------------
# DQ gate
# --------------------------------------------------------------------------------------


def test_unadjusted_three_percent_jump_is_caught_by_dq_gate(tmp_path: Path) -> None:
    w = make_world(tmp_path, carry=0.40, noise=0.0, sigma=0.005)
    chain = w.chain()
    bad = build_continuous(chain, rule=DAYS_RULE, adjustment="none")
    rep = assess_viop_quality(chain, bad)
    assert "unadjusted_roll_jump" in rep.flags
    assert str(rep.level.value).lower() == "low"
    assert len(rep.roll_jump_dates) == len(bad.rolls)
    assert 0.02 < rep.max_roll_jump < 0.06, "carry 40% over ~1 month is a ~3% jump, far below the 13% spot gate"
    for adj in ("ratio", "difference"):
        good = build_continuous(chain, rule=DAYS_RULE, adjustment=adj)  # type: ignore[arg-type]
        ok = assess_viop_quality(chain, good)
        assert "unadjusted_roll_jump" not in ok.flags, adj
        assert ok.roll_jump_dates == ()
        assert ok.max_roll_jump <= 1e-6


def test_dq_clean_chain_has_no_flags_and_thin_back_months_do_not_flag(tmp_path: Path) -> None:
    w = make_world(tmp_path)  # back months have 500 contracts of volume; third month even thinner
    chain = w.chain()
    rep = assess_viop_quality(chain, build_continuous(chain, rule=DAYS_RULE))
    assert rep.flags == ()
    assert str(rep.level.value).lower() == "good"
    assert rep.illiquid_ratio == pytest.approx(0.0, abs=1e-12)
    # back months with ZERO activity must still not flag if the held (front) segments are liquid
    w2 = make_world(tmp_path, name="thin.csv", zero_liquidity=set())
    df = pd.read_csv(w2.path)
    dates = pd.to_datetime(df["Date"])
    held_mask = np.zeros(len(df), dtype=bool)
    for k, code in enumerate(w2.codes):
        lo = w2.bd_before_expiry(k - 1, 2) if k > 0 else w2.cal[0] - pd.Timedelta(days=1)
        hi = w2.bd_before_expiry(k, 2) if k < len(w2.codes) - 1 else w2.expiries[-1]
        held_mask |= ((df["Contract"] == code) & (dates > lo) & (dates <= hi)).to_numpy()
    df.loc[~held_mask, ["Volume", "OpenInterest"]] = 0.0
    df.to_csv(w2.path, index=False)
    chain2 = w2.chain()
    rep2 = assess_viop_quality(chain2, build_continuous(chain2, rule=DAYS_RULE))
    assert "illiquid_front_month" not in rep2.flags


def test_dq_illiquid_held_segments_flag(tmp_path: Path) -> None:
    w = make_world(tmp_path, n_contracts=4, zero_liquidity={1, 2})
    chain = w.chain()
    rep = assess_viop_quality(chain, build_continuous(chain, rule=DAYS_RULE))
    assert "illiquid_front_month" in rep.flags
    assert str(rep.level.value).lower() == "low"
    assert rep.illiquid_ratio > 0.20


def test_dq_expired_contract_flag_when_as_of_is_past_last_expiry(tmp_path: Path) -> None:
    w = make_world(tmp_path, n_contracts=3)
    chain = w.chain()
    cc = build_continuous(chain, rule=DAYS_RULE)
    assert "expired_contract" not in assess_viop_quality(chain, cc).flags
    late = (w.expiries[-1] + pd.Timedelta(days=10)).date()
    rep = assess_viop_quality(chain, cc, as_of=late)
    assert "expired_contract" in rep.flags
    assert str(rep.level.value).lower() == "low"


def test_dq_bars_after_expiry_flags_expired_contract(tmp_path: Path) -> None:
    w = make_world(tmp_path, n_contracts=3, name="post_exp.csv")
    df = pd.read_csv(w.path)
    last_code = w.codes[-1]
    extra = df[df["Contract"] == last_code].iloc[[-1]].copy()
    extra["Date"] = f"{w.expiries[-1] + pd.Timedelta(days=4):%Y-%m-%d}"
    pd.concat([df, extra], ignore_index=True).to_csv(w.path, index=False)
    chain = w.chain()
    cc = build_continuous(chain, rule=DAYS_RULE)
    rep = assess_viop_quality(chain, cc)
    assert "expired_contract" in rep.flags
    assert last_code in rep.expired_contracts
    assert str(rep.level.value).lower() == "low"


def test_dq_liquidity_unknown_warns_when_volume_and_oi_all_nan(tmp_path: Path) -> None:
    w = make_world(tmp_path, n_contracts=3, name="no_liq.csv")
    df = pd.read_csv(w.path)
    df["Volume"] = np.nan
    df["OpenInterest"] = np.nan
    df.to_csv(w.path, index=False)
    chain = w.chain()
    cc = build_continuous(chain, rule=DAYS_RULE)
    rep = assess_viop_quality(chain, cc)
    assert "liquidity_unknown" in rep.flags
    assert "illiquid_front_month" not in rep.flags
    assert str(rep.level.value).lower() in ("warn", "warning")


def test_directory_loader_stem_fallback_and_synthetic_viop_consistency(tmp_path: Path) -> None:
    w = make_world(tmp_path, n_contracts=3, name="dir_src.csv")
    df = pd.read_csv(w.path)
    sub = tmp_path / "contracts_dir"
    sub.mkdir()
    for code, part in df.groupby("Contract"):
        part.drop(columns=["Contract"]).to_csv(sub / f"{code}.csv", index=False)
    loaded = load_contracts(sub)
    assert [c.spec.contract_code for c in loaded] == w.codes
    syn1 = generate_synthetic_viop(n_days=260, carry=0.35, seed=123)
    syn2 = generate_synthetic_viop(n_days=260, carry=0.35, seed=123)
    pd.testing.assert_series_equal(syn1.spot, syn2.spot)
    cc = build_continuous(syn1.contracts, rule=DAYS_RULE, adjustment="ratio")
    assert len(cc.rolls) >= 5
    assert np.all(np.isfinite(continuous_log_returns(cc)))


# --------------------------------------------------------------------------------------
# Paired block bootstrap
# --------------------------------------------------------------------------------------


def _alpha(r: np.ndarray) -> float:
    return float(dfa1(np.asarray(r, dtype=float), min_scale=default_min_scale(len(r))).alpha)


def _pair(n: int, seed: int, mix: float) -> tuple[np.ndarray, np.ndarray]:
    """Spot = noise; futures = same noise plus a persistent AR(0.9) component of strength `mix`."""
    rng = np.random.default_rng(seed)
    common = rng.standard_normal(n)
    ar = np.zeros(n)
    e = rng.standard_normal(n)
    for t in range(1, n):
        ar[t] = 0.9 * ar[t - 1] + e[t]
    spot = 0.01 * (common + 0.3 * rng.standard_normal(n))
    fut = 0.01 * (common + mix * ar)
    return spot, fut


def _ref_paired_bootstrap(rs: np.ndarray, rf: np.ndarray, n_boot: int, seed: int):  # type: ignore[no-untyped-def]
    n = len(rs)
    blk = math.ceil(math.sqrt(n))
    nb = math.ceil(n / blk)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, nb))
    ms = default_min_scale(n)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        idx = ((starts[b][:, None] + np.arange(blk)[None, :]) % n).ravel()[:n]
        deltas[b] = dfa1(rf[idx], min_scale=ms).alpha - dfa1(rs[idx], min_scale=ms).alpha
    delta = _alpha(rf) - _alpha(rs)
    e = np.sort(np.abs(deltas - deltas.mean()))
    w = e[math.ceil(0.95 * (n_boot + 1)) - 1]
    p = (1 + int(np.sum(e >= abs(delta)))) / (n_boot + 1)
    return delta, delta - w, delta + w, p, blk


def test_paired_bootstrap_delta_is_alpha_fut_minus_alpha_spot_and_matches_reference() -> None:
    rs, rf = _pair(256, seed=3, mix=0.25)
    res = paired_block_bootstrap_delta(rs, rf, n_boot=99, seed=5)
    delta, lo, hi, p, blk = _ref_paired_bootstrap(rs, rf, 99, 5)
    assert res.delta == pytest.approx(_alpha(rf) - _alpha(rs), abs=1e-12)
    assert res.block_length == blk == math.ceil(math.sqrt(256)) == 16
    assert res.n_boot == 99
    assert res.delta == pytest.approx(delta, abs=1e-12)
    assert res.p_value == pytest.approx(p, abs=1e-12)
    assert res.ci_low == pytest.approx(lo, abs=1e-9)
    assert res.ci_high == pytest.approx(hi, abs=1e-9)
    assert res.ci_low <= res.delta <= res.ci_high
    assert 1 / 100 <= res.p_value <= 1.0


def test_paired_bootstrap_same_seed_deterministic_and_default_block_length() -> None:
    rs, rf = _pair(300, seed=9, mix=0.2)
    a = paired_block_bootstrap_delta(rs, rf, n_boot=49, seed=11)
    b = paired_block_bootstrap_delta(rs, rf, n_boot=49, seed=11)
    assert a == b
    assert a.block_length == math.ceil(math.sqrt(300))
    c = paired_block_bootstrap_delta(rs, rf, n_boot=49, block_length=10, seed=11)
    assert c.block_length == 10


def test_paired_bootstrap_identical_legs_delta_zero_p_one() -> None:
    rs, _ = _pair(256, seed=4, mix=0.0)
    res = paired_block_bootstrap_delta(rs, rs.copy(), n_boot=99, seed=1)
    assert res.delta == 0.0
    assert res.p_value == 1.0
    assert res.ci_low <= 0.0 <= res.ci_high
    assert res.boot_std == pytest.approx(0.0, abs=1e-12)
    assert abs(res.boot_mean) < 1e-12


def test_paired_bootstrap_leg_swap_flips_sign() -> None:
    rs, rf = _pair(256, seed=21, mix=0.35)
    a = paired_block_bootstrap_delta(rs, rf, n_boot=99, seed=3)
    b = paired_block_bootstrap_delta(rf, rs, n_boot=99, seed=3)
    assert a.delta == pytest.approx(-b.delta, abs=1e-12)
    assert a.ci_low == pytest.approx(-b.ci_high, abs=1e-9)
    assert a.ci_high == pytest.approx(-b.ci_low, abs=1e-9)
    assert a.boot_mean == pytest.approx(-b.boot_mean, abs=1e-12)
    assert a.boot_std == pytest.approx(b.boot_std, abs=1e-12)
    assert a.p_value == pytest.approx(b.p_value, abs=1e-12)
    assert a.delta != 0.0


def test_paired_bootstrap_ci_excludes_zero_iff_p_at_most_five_percent() -> None:
    seen_sig = seen_ns = 0
    for i, mix in enumerate([0.0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.2, 0.3, 0.45, 0.7, 1.0, 1.6]):
        rs, rf = _pair(220, seed=100 + i, mix=mix)
        res = paired_block_bootstrap_delta(rs, rf, n_boot=99, seed=i)
        excludes = res.ci_low > 0.0 or res.ci_high < 0.0
        assert excludes == (res.p_value <= 0.05), (mix, res)
        seen_sig += int(excludes)
        seen_ns += int(not excludes)
    assert seen_sig >= 1 and seen_ns >= 1, "falsifier needs both sides of the 5% boundary exercised"


# --------------------------------------------------------------------------------------
# estimate_divergence: price-first date join, basis from RAW prices
# --------------------------------------------------------------------------------------


def _div_world(tmp_path: Path) -> tuple[World, object]:
    w = make_world(tmp_path, n_contracts=12, carry=0.40, noise=0.0005, sigma=0.015, seed=17, name="div.csv")
    cc = build_continuous(w.chain(), rule=DAYS_RULE, adjustment="ratio")
    return w, cc


def test_divergence_joins_prices_then_returns_and_matches_independent_alphas(tmp_path: Path) -> None:
    w, cc = _div_world(tmp_path)
    rng = np.random.default_rng(1)
    drop = rng.choice(np.arange(1, len(w.spot) - 1), size=9, replace=False)
    spot = w.spot.drop(w.spot.index[drop])  # spot misses days the futures traded
    extra = pd.Series(
        50.0 + np.arange(6.0), index=pd.DatetimeIndex(pd.date_range("2024-02-03", periods=6, freq="7D"))
    )  # Saturdays only the spot series has (junk prices that must be dropped by the join)
    spot = pd.concat([spot, extra]).sort_index()
    fut_close = cc.df["Close"]  # type: ignore[attr-defined]
    fut_close.index = pd.DatetimeIndex(fut_close.index)
    common = spot.index.intersection(fut_close.index)
    rs = np.diff(np.log(spot.loc[common].to_numpy(dtype=float)))
    rf = np.diff(np.log(fut_close.loc[common].to_numpy(dtype=float)))
    res = estimate_divergence(spot, cc, n_boot=49, seed=5, min_n=128)  # type: ignore[arg-type]
    assert res.n == len(common) - 1 == len(rs)
    assert res.start == f"{common[0]:%Y-%m-%d}" or res.start == f"{common[1]:%Y-%m-%d}"
    assert res.end == f"{common[-1]:%Y-%m-%d}"
    assert res.delta_h == pytest.approx(_alpha(rf) - _alpha(rs), abs=1e-12)
    assert res.delta_h == pytest.approx(res.h_futures - res.h_spot, abs=1e-12)
    assert res.return_corr == pytest.approx(float(np.corrcoef(rs, rf)[0, 1]), abs=1e-9)
    boot = paired_block_bootstrap_delta(rs, rf, n_boot=49, seed=5)
    assert (res.ci_low, res.ci_high, res.p_value) == pytest.approx((boot.ci_low, boot.ci_high, boot.p_value), abs=1e-12)
    assert res.block_length == math.ceil(math.sqrt(res.n)) and res.n_boot == 49 and res.seed == 5
    # a return-level join (the documented mistake) gives a different sample
    assert len(np.diff(np.log(spot.to_numpy(dtype=float)))) != res.n


def test_divergence_basis_uses_raw_held_futures_and_spot_raw(tmp_path: Path) -> None:
    w, cc = _div_world(tmp_path)
    raw = cc.df["RawClose"]  # type: ignore[attr-defined]
    raw.index = pd.DatetimeIndex(raw.index)
    spot_adj = w.spot * 0.8  # e.g. dividend-adjusted closes; basis must use spot_raw instead
    r1 = estimate_divergence(spot_adj, cc, spot_raw=w.spot, n_boot=19, seed=1, min_n=128)  # type: ignore[arg-type]
    common = w.spot.index.intersection(raw.index)
    want = float(np.mean(np.log(raw.loc[common].to_numpy() / w.spot.loc[common].to_numpy())))
    assert r1.mean_log_basis == pytest.approx(want, abs=1e-9)
    r2 = estimate_divergence(spot_adj, cc, n_boot=19, seed=1, min_n=128)  # type: ignore[arg-type]
    want_adj = float(np.mean(np.log(raw.loc[common].to_numpy() / spot_adj.loc[common].to_numpy())))
    assert r2.mean_log_basis == pytest.approx(want_adj, abs=1e-9)
    assert r1.mean_log_basis != pytest.approx(r2.mean_log_basis, abs=1e-3)
    assert r1.mean_annualized_basis > 0.0  # carry +40%


def test_divergence_window_uses_last_window_returns(tmp_path: Path) -> None:
    w, cc = _div_world(tmp_path)
    res = estimate_divergence(w.spot, cc, window=200, n_boot=19, seed=2, min_n=128)  # type: ignore[arg-type]
    assert res.n == 200
    assert res.end == f"{w.spot.index[-1]:%Y-%m-%d}"
