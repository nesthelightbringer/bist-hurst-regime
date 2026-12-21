"""bist-hurst-regime: Statistically calibrated Hurst exponent regime engine for BIST100."""

from __future__ import annotations

from .core.estimate import HurstResult, estimate_hurst
from .core.regime import Confidence, HysteresisConfig, Regime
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

__version__ = "0.1.1"

__all__ = [
    "Confidence",
    "HistoryStore",
    "HurstResult",
    "HysteresisConfig",
    "Regime",
    "RegimeScanner",
    "ScanConfig",
    "ScanResult",
    "TickerProfile",
    "TickerSignal",
    "Transition",
    "Universe",
    "__version__",
    "check_universe_integrity",
    "estimate_hurst",
    "load_universe",
]
