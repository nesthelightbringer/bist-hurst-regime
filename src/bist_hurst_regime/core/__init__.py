"""Core mathematical Hurst estimation, null calibration, and regime engine."""

from __future__ import annotations

from .lo_rs import (
    LoRSResult,
    andrews_ar1_lag,
    estimate_lo_rs,
    lo_range_cdf,
    lo_range_sf,
    lo_rs_batch,
)
from .spectral import (
    SpectralResult,
    estimate_gph,
    estimate_local_whittle,
    gph_batch,
    local_whittle_batch,
    periodogram,
)

__all__ = [
    "LoRSResult",
    "SpectralResult",
    "andrews_ar1_lag",
    "estimate_gph",
    "estimate_lo_rs",
    "estimate_local_whittle",
    "gph_batch",
    "lo_range_cdf",
    "lo_range_sf",
    "lo_rs_batch",
    "local_whittle_batch",
    "periodogram",
]
