"""Scanner configuration and statistically calibrated timeframe presets."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..core.regime import HysteresisConfig


@dataclass(frozen=True)
class TimeframeSpec:
    """Statistically calibrated timeframe specification."""

    label: str
    base_interval: str
    default_window: int
    k_confirm: int
    min_n: int
    experimental: bool = False
    low_precision_default: bool = False


TIMEFRAME_SPECS: dict[str, TimeframeSpec] = {
    "D": TimeframeSpec(
        label="D",
        base_interval="1d",
        default_window=250,
        k_confirm=3,
        min_n=128,
    ),
    "W": TimeframeSpec(
        label="W",
        base_interval="1d",
        default_window=156,
        k_confirm=2,
        min_n=100,
    ),
    "M": TimeframeSpec(
        label="M",
        base_interval="1d",
        default_window=120,
        k_confirm=1,
        min_n=80,
        low_precision_default=True,
    ),
    "1H": TimeframeSpec(
        label="1H",
        base_interval="1h",
        default_window=480,
        k_confirm=4,
        min_n=128,
        experimental=True,
    ),
}


def get_timeframe_spec(label: str) -> TimeframeSpec:
    """Look up a supported timeframe spec (D, W, M, 1H)."""
    key = label.strip().upper()
    if key not in TIMEFRAME_SPECS:
        raise ValueError(
            f"Unsupported timeframe '{label}'. Valid options: {', '.join(TIMEFRAME_SPECS)}"
        )
    return TIMEFRAME_SPECS[key]


@dataclass(frozen=True)
class ScanConfig:
    """Configuration for a BIST Hurst regime scan."""

    index: str = "XU100"
    symbols: tuple[str, ...] | None = None
    sector: str | None = None
    timeframes: tuple[str, ...] = ("D", "W")
    window_override: int | None = None
    null_mode: str = "wild"
    n_boot: int = 299
    fdr_q: float = 0.10
    hysteresis: HysteresisConfig = field(default_factory=HysteresisConfig)
    replay_history_bars: int = 60
    seed: int = 20261218
    allow_experimental: bool = False
    use_cache: bool = True
    save_history: bool = True
    force_short_window: bool = False
    auto_update_universe: bool = True
    allow_stale: bool = False
