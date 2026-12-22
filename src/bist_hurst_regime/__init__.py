"""bist-hurst-regime: Statistically calibrated Hurst exponent regime engine for BIST100."""

from __future__ import annotations

from .core.estimate import HurstResult, estimate_hurst
from .core.lo_rs import LoRSResult, estimate_lo_rs
from .core.regime import Confidence, HysteresisConfig, Regime
from .core.spectral import SpectralResult, estimate_gph, estimate_local_whittle
from .scanner import (
    HistoryStore,
    RegimeScanner,
    ScanConfig,
    ScanResult,
    TickerProfile,
    TickerSignal,
    Transition,
)
from .universe import Universe, check_universe_integrity, load_universe

__version__ = "0.1.2"

__all__ = [
    "Confidence",
    "HistoryStore",
    "HurstResult",
    "HysteresisConfig",
    "LoRSResult",
    "Regime",
    "RegimeScanner",
    "ScanConfig",
    "ScanResult",
    "SpectralResult",
    "TickerProfile",
    "TickerSignal",
    "Transition",
    "Universe",
    "__version__",
    "check_universe_integrity",
    "estimate_gph",
    "estimate_hurst",
    "estimate_lo_rs",
    "estimate_local_whittle",
    "load_universe",
]
