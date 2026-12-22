"""Synthetic VİOP single-stock futures for offline tests and demos.

Spot follows ``exp(cumsum(sigma * fGn(h)))``. Each listed contract trades at
``F = S * exp(carry * days_to_expiry / 365 + noise)``, so ``carry > 0`` gives contango and
``carry < 0`` gives backwardation. Expiry is the last business day of the month (weekends only;
no exchange holiday calendar) and ``listed_months`` contracts trade concurrently (three at
Borsa İstanbul). Volume and open interest migrate from the front to the next contract in the
last days before expiry, which is what the crossover roll rule detects; back months stay thin.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bist_hurst_regime.synthetic import generate_fgn
from bist_hurst_regime.viop.contracts import FuturesContractBars, FuturesContractSpec

__all__ = ["SyntheticViop", "generate_synthetic_viop"]

_VOLUME_SCALE = 20_000.0
_OI_SCALE = 50_000.0
_VOLUME_SWITCH_DAYS = 8.0
_OI_SWITCH_DAYS = 12.0


@dataclass(frozen=True, eq=False)
class SyntheticViop:
    """Spot closes plus the listed futures contracts (sorted by expiry)."""

    spot: pd.Series
    contracts: tuple[FuturesContractBars, ...]


def _month_bounds(
    first: pd.Timestamp, n_months: int, listed_months: int
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """``(listing_start, expiry)`` for each contract month."""
    out: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    month0 = pd.Timestamp(year=first.year, month=first.month, day=1)
    for m in range(n_months + listed_months):
        month = month0 + pd.DateOffset(months=m)
        expiry = pd.Timestamp(month) + pd.offsets.BMonthEnd(0)
        list_start = pd.Timestamp(month) - pd.DateOffset(months=listed_months - 1)
        out.append((pd.Timestamp(list_start), pd.Timestamp(expiry)))
    return out


def generate_synthetic_viop(
    *,
    underlying: str = "THYAO",
    start: str = "2024-01-01",
    n_days: int = 500,
    h: float = 0.5,
    sigma: float = 0.02,
    carry: float = 0.40,
    basis_noise: float = 0.001,
    listed_months: int = 3,
    seed: int = 42,
) -> SyntheticViop:
    """Generate a spot series and a multi-expiry futures chain."""
    if n_days < 2:
        raise ValueError(f"n_days must be >= 2, got {n_days}")
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    if basis_noise < 0.0:
        raise ValueError(f"basis_noise must be >= 0, got {basis_noise}")
    if listed_months < 1:
        raise ValueError(f"listed_months must be >= 1, got {listed_months}")

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_days, name="Date")
    rets = sigma * generate_fgn(n_days, h, seed=rng)
    spot_arr = 100.0 * np.exp(np.cumsum(rets))
    spot = pd.Series(spot_arr, index=dates, name="Close", dtype=np.float64)

    n_months = (dates[-1].year - dates[0].year) * 12 + (dates[-1].month - dates[0].month) + 1
    candidates: list[tuple[pd.Timestamp, pd.DatetimeIndex]] = []
    for list_start, expiry in _month_bounds(dates[0], n_months, listed_months):
        window = dates[(dates >= list_start) & (dates <= expiry)]
        if len(window) > 0:
            candidates.append((expiry, window))
    candidates.sort(key=lambda item: item[0])

    n_c = len(candidates)
    alive = np.zeros((n_c, n_days), dtype=bool)
    bdays_left = np.zeros((n_c, n_days), dtype=np.float64)
    date_pos = {d: i for i, d in enumerate(dates)}
    dates64 = dates.to_numpy().astype("datetime64[D]")
    for c, (expiry, window) in enumerate(candidates):
        cols = np.array([date_pos[d] for d in window], dtype=np.int64)
        alive[c, cols] = True
        exp64 = np.datetime64(expiry.date().isoformat(), "D")
        bdays_left[c, cols] = np.busday_count(dates64[cols], exp64)
    rank = np.cumsum(alive, axis=0) - 1  # position among alive contracts, ordered by expiry
    # business days to expiry of the front contract (rank 0) at each date
    front_days = np.zeros(n_days, dtype=np.float64)
    for t in range(n_days):
        cs = np.flatnonzero(alive[:, t])
        front_days[t] = bdays_left[cs[0], t] if cs.size else 0.0

    contracts: list[FuturesContractBars] = []
    yy_mm = "{:02d}{:02d}"
    for c, (expiry, window) in enumerate(candidates):
        cols = np.array([date_pos[d] for d in window], dtype=np.int64)
        tau = np.array([(expiry - d).days for d in window], dtype=np.float64)
        settle = spot_arr[cols] * np.exp(
            carry * tau / 365.0 + rng.normal(0.0, basis_noise, size=len(cols))
        )
        close = settle * np.exp(rng.normal(0.0, basis_noise / 2.0, size=len(cols)))
        rk = rank[c, cols]
        own = bdays_left[c, cols]
        fd = front_days[cols]
        vol_w = np.where(
            rk == 0,
            np.clip(own / _VOLUME_SWITCH_DAYS, 0.1, 1.0),
            np.where(
                rk == 1,
                0.05 + 0.95 * np.clip((_VOLUME_SWITCH_DAYS - fd) / _VOLUME_SWITCH_DAYS, 0.0, 1.0),
                0.02,
            ),
        )
        oi_w = np.where(
            rk == 0,
            np.clip(own / _OI_SWITCH_DAYS, 0.15, 1.0),
            np.where(
                rk == 1,
                0.05 + 0.95 * np.clip((_OI_SWITCH_DAYS - fd) / _OI_SWITCH_DAYS, 0.0, 1.0),
                0.02,
            ),
        )
        volume = np.maximum(
            1.0, np.round(_VOLUME_SCALE * vol_w * rng.lognormal(0.0, 0.15, size=len(cols)))
        )
        oi = np.maximum(
            1.0, np.round(_OI_SCALE * oi_w * rng.lognormal(0.0, 0.10, size=len(cols)))
        )
        df = pd.DataFrame(
            {"Close": close, "Settlement": settle, "Volume": volume, "OpenInterest": oi},
            index=pd.DatetimeIndex(window, name="Date"),
            dtype=np.float64,
        )
        code = f"F_{underlying}{yy_mm.format(expiry.month, expiry.year % 100)}"
        spec = FuturesContractSpec(
            contract_code=code,
            underlying=underlying,
            expiry=expiry.date(),
            multiplier=100.0,
            currency="TRY",
        )
        contracts.append(FuturesContractBars(spec=spec, df=df))
    return SyntheticViop(spot=spot, contracts=tuple(contracts))
