"""Continuous futures series: roll rules, back-adjustment, and return construction.

Roll convention (frozen)
------------------------
* The ``roll_date`` close belongs to the **outgoing** contract. On that date
  ``ratio = P_in / P_out`` and ``offset = P_in - P_out``.
* Earlier prices are multiplied (ratio) or shifted (difference) by the product (sum) of **all
  later** factors, so the latest contract is never adjusted and every within-contract return is
  reproduced exactly on every bar.
* The calendar is the union of dates over all legs. With ``k = roll_days_before_expiry`` and
  ``b`` = business days after the last observed date up to expiry (0 if already passed): if
  ``b > k`` there is no roll yet (data ends early); otherwise the target index is
  ``(last calendar index <= expiry) - (k - b)``.
* ``days_before_expiry``: last common date in ``(previous roll, target]``, else the first common
  date in ``(target, expiry]``.
* ``volume_oi_crossover``: signal at close ``s`` when ``next > front`` (strict, NaN never
  triggers); roll on the first common date in ``(s, deadline]`` where the deadline is the days
  rule's target; otherwise fall back to the days rule. Rolls never reverse.
* Missing overlap: the factor is NaN (never 1), earlier adjusted prices are NaN, a
  ``missing_overlap`` event is recorded and :func:`continuous_log_returns` raises.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bist_hurst_regime.viop.contracts import ContractDataError, FuturesContractBars

__all__ = [
    "Adjustment",
    "ContinuousContract",
    "MissingRollOverlapError",
    "NonPositivePriceError",
    "RollEvent",
    "RollRule",
    "UnadjustedRollError",
    "build_continuous",
    "continuous_log_returns",
]

Adjustment = Literal["ratio", "difference", "none"]
FloatArray = NDArray[np.float64]

_VALID_ADJUSTMENTS = ("ratio", "difference", "none")
_VALID_KINDS = ("days_before_expiry", "volume_oi_crossover")
_VALID_METRICS = ("volume", "open_interest", "either")


class NonPositivePriceError(ValueError):
    """Adjusted continuous prices are <= 0, so log returns are undefined."""


class MissingRollOverlapError(ValueError):
    """A roll had no common observation date; the adjustment factor is unknown."""


class UnadjustedRollError(ValueError):
    """``adjustment='none'`` series contain roll jumps and cannot yield returns."""


@dataclass(frozen=True)
class RollRule:
    """When to move from the front contract to the next one."""

    kind: Literal["days_before_expiry", "volume_oi_crossover"] = "days_before_expiry"
    roll_days_before_expiry: int = 2  # also the crossover deadline
    crossover_metric: Literal["volume", "open_interest", "either"] = "either"

    def __post_init__(self) -> None:
        if self.kind not in _VALID_KINDS:
            raise ValueError(f"unknown roll rule kind {self.kind!r}")
        if self.crossover_metric not in _VALID_METRICS:
            raise ValueError(f"unknown crossover metric {self.crossover_metric!r}")
        if int(self.roll_days_before_expiry) != self.roll_days_before_expiry:
            raise ValueError("roll_days_before_expiry must be an integer")
        if self.roll_days_before_expiry < 0:
            raise ValueError("roll_days_before_expiry must be >= 0")


@dataclass(frozen=True)
class RollEvent:
    """One roll from an outgoing to an incoming contract."""

    roll_date: date
    from_contract: str
    to_contract: str
    from_price: float
    to_price: float
    ratio_factor: float
    diff_offset: float
    reason: str  # days_before_expiry | volume_crossover | oi_crossover | expiry_fallback
    #              | missing_overlap


@dataclass(frozen=True, eq=False)
class ContinuousContract:
    """Back-adjusted continuous series plus its roll log.

    ``df`` columns: ``Close`` (adjusted), ``RawClose`` (held contract's raw price in
    ``price_field``), ``Contract``, ``Expiry``, ``DaysToExpiry`` (calendar days), ``Volume``,
    ``OpenInterest``; indexed by ``Date``.
    """

    underlying: str
    df: pd.DataFrame
    rolls: tuple[RollEvent, ...]
    adjustment: Adjustment
    rule: RollRule
    price_field: str
    warnings: tuple[str, ...]


@dataclass
class _Leg:
    code: str
    expiry: pd.Timestamp
    price: FloatArray  # aligned to calendar, NaN where no bar
    volume: FloatArray
    oi: FloatArray
    has: NDArray[np.bool_]


def _normalized_frame(bars: FuturesContractBars) -> pd.DataFrame:
    df = bars.df
    idx = pd.DatetimeIndex(df.index).normalize()
    if bool(idx.duplicated().any()):
        raise ContractDataError(f"contract {bars.spec.contract_code!r}: duplicate dates")
    out = df.copy()
    out.index = pd.DatetimeIndex(idx, name="Date")
    sorted_df: pd.DataFrame = out.sort_index()
    return sorted_df


def _business_days_after(last: pd.Timestamp, expiry: pd.Timestamp) -> int:
    if expiry <= last:
        return 0
    start = np.datetime64((last + pd.Timedelta(days=1)).date().isoformat(), "D")
    stop = np.datetime64((expiry + pd.Timedelta(days=1)).date().isoformat(), "D")
    return int(np.busday_count(start, stop))


def _first_true(mask: NDArray[np.bool_], lo: int, hi: int) -> int | None:
    """First True index in ``[lo, hi]`` (inclusive) or None."""
    if hi < lo or lo >= len(mask):
        return None
    hits = np.flatnonzero(mask[lo : hi + 1])
    return int(lo + hits[0]) if hits.size else None


def _last_true(mask: NDArray[np.bool_], lo: int, hi: int) -> int | None:
    if hi < lo or lo >= len(mask):
        return None
    hits = np.flatnonzero(mask[lo : hi + 1])
    return int(lo + hits[-1]) if hits.size else None


def _gt(a: FloatArray, b: FloatArray) -> NDArray[np.bool_]:
    with np.errstate(invalid="ignore"):
        return np.asarray(a > b, dtype=np.bool_)  # NaN compares False


def _decide_roll(
    cal: pd.DatetimeIndex,
    front: _Leg,
    nxt: _Leg,
    rule: RollRule,
    lo: int,
    sig_lo: int,
) -> tuple[int, str] | None:
    """Return ``(roll_index, reason)`` or None when the front is held on."""
    n = len(cal)
    k = int(rule.roll_days_before_expiry)
    b = _business_days_after(pd.Timestamp(cal[-1]), front.expiry)
    idx_e = int(cal.searchsorted(front.expiry, side="right")) - 1
    target: int | None = None
    if b <= k and idx_e >= 0:
        target = max(idx_e - (k - b), 0)
    common = front.has & nxt.has

    if rule.kind == "volume_oi_crossover":
        deadline = target if target is not None else n - 1
        vol_t = _gt(nxt.volume, front.volume)
        oi_t = _gt(nxt.oi, front.oi)
        if rule.crossover_metric == "volume":
            trig = vol_t
        elif rule.crossover_metric == "open_interest":
            trig = oi_t
        else:
            trig = vol_t | oi_t
        s = _first_true(trig, sig_lo, deadline - 1)
        if s is not None:
            exec_idx = _first_true(common, s + 1, deadline)
            if exec_idx is not None:
                if rule.crossover_metric == "open_interest":
                    reason = "oi_crossover"
                elif rule.crossover_metric == "volume" or bool(vol_t[s]):
                    reason = "volume_crossover"
                else:
                    reason = "oi_crossover"
                return exec_idx, reason

    if target is None:
        return None
    before = _last_true(common, lo, target)
    if before is not None:
        return before, "days_before_expiry"
    after = _first_true(common, max(target + 1, lo), idx_e)
    if after is not None:
        return after, "expiry_fallback"
    return max(target, lo), "missing_overlap"


def build_continuous(
    chain: Sequence[FuturesContractBars],
    *,
    rule: RollRule | None = None,
    adjustment: Adjustment = "ratio",
    price_field: Literal["Settlement", "Close"] = "Settlement",
) -> ContinuousContract:
    """Stitch a chain of contracts into one back-adjusted continuous series."""
    rule = rule or RollRule()
    if adjustment not in _VALID_ADJUSTMENTS:
        raise ValueError(f"unknown adjustment {adjustment!r}")
    if price_field not in ("Settlement", "Close"):
        raise ValueError(f"price_field must be 'Settlement' or 'Close', got {price_field!r}")
    if len(chain) == 0:
        raise ContractDataError("empty contract chain")
    underlyings = {c.spec.underlying for c in chain}
    if len(underlyings) != 1:
        raise ContractDataError(f"chain mixes underlyings {sorted(underlyings)}")
    codes = [c.spec.contract_code for c in chain]
    if len(set(codes)) != len(codes):
        raise ContractDataError("duplicate contract codes in chain")
    expiries = [c.spec.expiry for c in chain]
    if len(set(expiries)) != len(expiries):
        raise ContractDataError("two contracts share the same expiry; disambiguate the chain")
    underlying = next(iter(underlyings))
    ordered = sorted(chain, key=lambda c: c.spec.expiry)

    warnings: list[str] = []
    prepared: list[tuple[FuturesContractBars, pd.DataFrame]] = []
    for bars in ordered:
        df = _normalized_frame(bars)
        if price_field not in df.columns:
            raise ContractDataError(
                f"contract {bars.spec.contract_code!r} has no {price_field!r} column"
            )
        expiry_ts = pd.Timestamp(bars.spec.expiry)
        px = df[price_field].astype(np.float64)
        px = px[px.notna()]
        if bool((px <= 0.0).any()) or not bool(np.isfinite(px.to_numpy()).all()):
            raise ContractDataError(
                f"contract {bars.spec.contract_code!r}: non-positive or non-finite {price_field}"
            )
        late = int((df.index > expiry_ts).sum())
        if late:
            warnings.append(f"{bars.spec.contract_code}: {late} bar(s) after expiry ignored")
        df = df.loc[(df.index <= expiry_ts) & df[price_field].notna()]
        if df.empty:
            warnings.append(f"{bars.spec.contract_code}: no usable bars, skipped")
            continue
        prepared.append((bars, df))
    if not prepared:
        raise ContractDataError("no contract has usable bars")

    cal = prepared[0][1].index
    for _, df in prepared[1:]:
        cal = cal.union(df.index)
    cal = pd.DatetimeIndex(cal.sort_values(), name="Date")
    n = len(cal)

    legs: list[_Leg] = []
    for bars, df in prepared:
        px_arr = df[price_field].reindex(cal).to_numpy(dtype=np.float64)
        if "Volume" in df.columns:
            vol = df["Volume"].reindex(cal).to_numpy(dtype=np.float64)
        else:
            vol = np.full(n, np.nan)
        if "OpenInterest" in df.columns:
            oi = df["OpenInterest"].reindex(cal).to_numpy(dtype=np.float64)
        else:
            oi = np.full(n, np.nan)
        legs.append(
            _Leg(
                code=bars.spec.contract_code,
                expiry=pd.Timestamp(bars.spec.expiry),
                price=px_arr,
                volume=vol,
                oi=oi,
                has=~np.isnan(px_arr),
            )
        )

    # --- walk the chain -------------------------------------------------------------
    first_idx = int(np.flatnonzero(legs[0].has)[0])
    row_idx: list[int] = []
    row_leg: list[int] = []
    roll_info: list[tuple[int, str]] = []  # (calendar index, reason)
    lo = first_idx
    sig_lo = first_idx
    i = 0
    while True:
        leg = legs[i]
        decision: tuple[int, str] | None = None
        if i + 1 < len(legs) and lo < n:
            decision = _decide_roll(cal, leg, legs[i + 1], rule, lo, sig_lo)
        end = decision[0] if decision is not None else n - 1
        if lo < n:
            held = np.flatnonzero(leg.has[lo : end + 1]) + lo
            row_idx.extend(int(x) for x in held)
            row_leg.extend([i] * len(held))
        if decision is None:
            break
        roll_info.append(decision)
        lo = decision[0] + 1
        sig_lo = decision[0]
        i += 1
    last_leg = i

    # --- roll events and adjustment factors -------------------------------------------
    events: list[RollEvent] = []
    for r, (ridx, reason) in enumerate(roll_info):
        out_leg, in_leg = legs[r], legs[r + 1]
        p_out = float(out_leg.price[ridx])
        p_in = float(in_leg.price[ridx])
        if reason == "missing_overlap" or np.isnan(p_out) or np.isnan(p_in):
            ratio = float("nan")
            offset = float("nan")
            reason = "missing_overlap"
            warnings.append(f"missing_roll_overlap: {out_leg.code}->{in_leg.code}")
        else:
            ratio = p_in / p_out
            offset = p_in - p_out
        events.append(
            RollEvent(
                roll_date=pd.Timestamp(cal[ridx]).date(),
                from_contract=out_leg.code,
                to_contract=in_leg.code,
                from_price=p_out,
                to_price=p_in,
                ratio_factor=ratio,
                diff_offset=offset,
                reason=reason,
            )
        )

    n_seg = last_leg + 1
    cum_ratio = np.ones(n_seg, dtype=np.float64)
    cum_offset = np.zeros(n_seg, dtype=np.float64)
    for s in range(n_seg - 2, -1, -1):
        cum_ratio[s] = cum_ratio[s + 1] * events[s].ratio_factor
        cum_offset[s] = cum_offset[s + 1] + events[s].diff_offset

    idx_arr = np.asarray(row_idx, dtype=np.int64)
    leg_arr = np.asarray(row_leg, dtype=np.int64)
    raw = np.array([legs[li].price[ri] for ri, li in zip(row_idx, row_leg, strict=True)])
    raw = raw.astype(np.float64)
    if adjustment == "ratio":
        close = raw * cum_ratio[leg_arr]
    elif adjustment == "difference":
        close = raw + cum_offset[leg_arr]
    else:
        close = raw.copy()
    if bool(np.any(close[~np.isnan(close)] <= 0.0)):
        warnings.append("non_positive_adjusted_price")

    dates = cal[idx_arr]
    expiry_col = pd.DatetimeIndex([legs[li].expiry for li in row_leg])
    out = pd.DataFrame(
        {
            "Close": close,
            "RawClose": raw,
            "Contract": [legs[li].code for li in row_leg],
            "Expiry": expiry_col,
            "DaysToExpiry": (expiry_col - dates).days.to_numpy(dtype=np.int64),
            "Volume": np.array([legs[li].volume[ri] for ri, li in zip(row_idx, row_leg, strict=True)]),
            "OpenInterest": np.array([legs[li].oi[ri] for ri, li in zip(row_idx, row_leg, strict=True)]),
        },
        index=pd.DatetimeIndex(dates, name="Date"),
    )
    return ContinuousContract(
        underlying=underlying,
        df=out,
        rolls=tuple(events),
        adjustment=adjustment,
        rule=rule,
        price_field=price_field,
        warnings=tuple(warnings),
    )


def continuous_log_returns(cc: ContinuousContract) -> pd.Series:
    """Log returns of the adjusted continuous series.

    Raises
    ------
    UnadjustedRollError
        ``adjustment='none'`` with at least one roll (roll jumps would pollute returns).
    MissingRollOverlapError
        A roll had no overlapping observation date.
    NonPositivePriceError
        Adjusted prices are <= 0 (typically ``difference`` adjustment under backwardation).
    """
    if cc.adjustment == "none" and len(cc.rolls) >= 1:
        raise UnadjustedRollError(
            "adjustment='none' series contain roll jumps; use 'ratio' or 'difference'"
        )
    missing = [r for r in cc.rolls if r.reason == "missing_overlap"]
    if missing:
        dates = ", ".join(r.roll_date.isoformat() for r in missing)
        raise MissingRollOverlapError(f"no overlapping bars at roll(s): {dates}")
    close = cc.df["Close"].to_numpy(dtype=np.float64)
    if close.size and (bool(np.any(np.isnan(close))) or bool(np.any(close <= 0.0))):
        raise NonPositivePriceError(
            "adjusted continuous prices are non-positive or NaN; "
            "use adjustment='ratio' (difference adjustment fails under deep backwardation)"
        )
    rets = np.diff(np.log(close))
    series: pd.Series = pd.Series(rets, index=cc.df.index[1:], name="log_return", dtype=np.float64)
    return series
