"""Unit tests for the VİOP data-quality gate."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from bist_hurst_regime.data.quality import QualityLevel
from bist_hurst_regime.viop import (
    FuturesContractBars,
    FuturesContractSpec,
    SyntheticViop,
    ViopQualityReport,
    assess_viop_quality,
    build_continuous,
    generate_synthetic_viop,
)

DATES = pd.bdate_range("2024-01-01", periods=40)


@pytest.fixture(scope="module")
def syn() -> SyntheticViop:
    return generate_synthetic_viop(n_days=260, seed=11)


def _copy_chain(chain: tuple[FuturesContractBars, ...]) -> list[FuturesContractBars]:
    return [FuturesContractBars(c.spec, c.df.copy()) for c in chain]


def _hand_chain(jump: float = 0.03) -> list[FuturesContractBars]:
    i = np.arange(len(DATES), dtype=np.float64)
    vol = np.full(len(DATES), 100.0)
    out = []
    for code, exp_idx, level in (("A", 29, 100.0), ("B", 39, 100.0 * (1.0 + jump))):
        price = level + 0.1 * i
        df = pd.DataFrame(
            {"Close": price, "Settlement": price, "Volume": vol, "OpenInterest": vol},
            index=pd.DatetimeIndex(DATES, name="Date"),
        )
        out.append(
            FuturesContractBars(FuturesContractSpec(code, "THYAO", DATES[exp_idx].date()), df)
        )
    return out


def test_clean_synthetic_chain_is_good(syn: SyntheticViop) -> None:
    cc = build_continuous(syn.contracts)
    rep = assess_viop_quality(syn.contracts, cc)
    assert isinstance(rep, ViopQualityReport)
    assert rep.level == QualityLevel.GOOD
    assert rep.ok
    assert rep.flags == ()
    assert rep.expired_contracts == () and rep.missing_overlap_dates == ()
    assert rep.roll_jump_dates == ()
    assert rep.max_roll_jump < 1e-9
    assert rep.illiquid_ratio == 0.0


def test_expired_contract_from_bars_after_expiry(syn: SyntheticViop) -> None:
    chain = _copy_chain(syn.contracts)
    first = chain[0]
    extra_idx = pd.DatetimeIndex([first.df.index[-1] + pd.offsets.BDay(1)], name="Date")
    extra = pd.DataFrame(first.df.iloc[[-1]].to_numpy(), index=extra_idx, columns=first.df.columns)
    chain[0] = FuturesContractBars(first.spec, pd.concat([first.df, extra]))
    rep = assess_viop_quality(chain, build_continuous(chain))
    assert "expired_contract" in rep.flags
    assert rep.expired_contracts == (first.spec.contract_code,)
    assert rep.level == QualityLevel.LOW
    assert not rep.ok


def test_expired_contract_from_as_of(syn: SyntheticViop) -> None:
    cc = build_continuous(syn.contracts)
    last_expiry = cc.df["Expiry"].iloc[-1].date()
    assert "expired_contract" not in assess_viop_quality(syn.contracts, cc).flags
    assert "expired_contract" not in assess_viop_quality(syn.contracts, cc, as_of=last_expiry).flags
    late = assess_viop_quality(syn.contracts, cc, as_of=date(2030, 1, 1))
    assert "expired_contract" in late.flags
    assert late.expired_contracts == (str(cc.df["Contract"].iloc[-1]),)


def test_missing_roll_overlap_flag() -> None:
    chain = _hand_chain()
    chain[1] = FuturesContractBars(chain[1].spec, chain[1].df.iloc[35:])
    cc = build_continuous(chain)
    rep = assess_viop_quality(chain, cc)
    assert "missing_roll_overlap" in rep.flags
    assert rep.level == QualityLevel.LOW
    assert rep.missing_overlap_dates == (cc.rolls[0].roll_date.isoformat(),)
    assert "missing_roll_overlap" not in assess_viop_quality(_hand_chain(), build_continuous(_hand_chain())).flags


def test_illiquid_front_month_counts_held_segments_only(syn: SyntheticViop) -> None:
    cc = build_continuous(syn.contracts)
    held = set(cc.df["Contract"])
    # thin / zero-volume back months that are never held must not flag
    thin = _copy_chain(syn.contracts)
    for c in thin:
        if c.spec.contract_code not in held:
            c.df["Volume"] = 0.0
            c.df["OpenInterest"] = 0.0
    assert "illiquid_front_month" not in assess_viop_quality(thin, build_continuous(thin)).flags
    # but the zero rows of a held contract do flag
    dead = _copy_chain(syn.contracts)
    for c in dead:
        c.df["Volume"] = 0.0
    cc_dead = build_continuous(dead)
    rep = assess_viop_quality(dead, cc_dead)
    assert "illiquid_front_month" in rep.flags
    assert rep.illiquid_ratio == pytest.approx(1.0)
    assert rep.level == QualityLevel.LOW
    # threshold is strict and configurable
    assert "illiquid_front_month" not in assess_viop_quality(
        dead, cc_dead, illiquid_threshold=1.0
    ).flags


def test_illiquid_via_open_interest_minimum() -> None:
    chain = _hand_chain()
    chain[0].df["OpenInterest"] = 0.0
    chain[1].df["OpenInterest"] = 0.0
    rep = assess_viop_quality(chain, build_continuous(chain))
    assert "illiquid_front_month" in rep.flags
    ok = assess_viop_quality(chain, build_continuous(chain), min_open_interest=0.0)
    assert "illiquid_front_month" not in ok.flags


def test_unadjusted_roll_jump_flagged_for_none_but_not_for_adjusted() -> None:
    chain = _hand_chain(jump=0.03)
    adjusted = assess_viop_quality(chain, build_continuous(chain))
    assert "unadjusted_roll_jump" not in adjusted.flags
    assert adjusted.max_roll_jump < 1e-9
    raw = build_continuous(chain, adjustment="none")
    rep = assess_viop_quality(chain, raw)
    assert "unadjusted_roll_jump" in rep.flags
    assert rep.level == QualityLevel.LOW
    assert rep.max_roll_jump == pytest.approx(abs(np.log(raw.rolls[0].ratio_factor)), rel=1e-9)
    assert rep.max_roll_jump > 0.025
    assert rep.roll_jump_dates == (DATES[28].date().isoformat(),)
    # difference adjustment obeys the identity too
    diff = assess_viop_quality(chain, build_continuous(chain, adjustment="difference"))
    assert "unadjusted_roll_jump" not in diff.flags
    # looser tolerance than the jump accepts it
    assert "unadjusted_roll_jump" not in assess_viop_quality(chain, raw, jump_tol=0.05).flags


def test_small_carry_jump_below_spot_limit_is_still_caught(syn: SyntheticViop) -> None:
    raw = build_continuous(syn.contracts, adjustment="none")
    rep = assess_viop_quality(syn.contracts, raw)
    assert "unadjusted_roll_jump" in rep.flags
    assert rep.max_roll_jump < 0.13  # far below the spot daily-limit DQ threshold
    rolls_with_next_bar = sum(
        1 for r in raw.rolls if pd.Timestamp(r.roll_date) < raw.df.index[-1]
    )
    assert rolls_with_next_bar >= 10
    assert len(rep.roll_jump_dates) == rolls_with_next_bar


def test_liquidity_unknown_is_warn_only(syn: SyntheticViop) -> None:
    chain = _copy_chain(syn.contracts)
    for c in chain:
        c.df["Volume"] = np.nan
        c.df["OpenInterest"] = np.nan
    rep = assess_viop_quality(chain, build_continuous(chain))
    assert rep.flags == ("liquidity_unknown",)
    assert rep.level == QualityLevel.WARN
    assert rep.ok
    assert rep.illiquid_ratio == 0.0
    # only one of the two missing is NOT unknown
    for c in chain:
        c.df["Volume"] = 10.0
    assert "liquidity_unknown" not in assess_viop_quality(chain, build_continuous(chain)).flags
