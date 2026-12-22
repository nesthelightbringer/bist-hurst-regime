"""VİOP single-stock futures: contracts, continuous series, DQ gate, and spot–futures divergence."""

from __future__ import annotations

from bist_hurst_regime.viop.continuous import (
    Adjustment,
    ContinuousContract,
    MissingRollOverlapError,
    NonPositivePriceError,
    RollEvent,
    RollRule,
    UnadjustedRollError,
    build_continuous,
    continuous_log_returns,
)
from bist_hurst_regime.viop.contracts import (
    ContractDataError,
    FuturesContractBars,
    FuturesContractSpec,
    load_contracts,
)
from bist_hurst_regime.viop.divergence import (
    PairedBootstrapResult,
    SpotFuturesDivergence,
    estimate_divergence,
    paired_block_bootstrap_delta,
)
from bist_hurst_regime.viop.quality import ViopQualityReport, assess_viop_quality
from bist_hurst_regime.viop.synthetic import SyntheticViop, generate_synthetic_viop

__all__ = [
    "Adjustment",
    "ContinuousContract",
    "ContractDataError",
    "FuturesContractBars",
    "FuturesContractSpec",
    "MissingRollOverlapError",
    "NonPositivePriceError",
    "PairedBootstrapResult",
    "RollEvent",
    "RollRule",
    "SpotFuturesDivergence",
    "SyntheticViop",
    "UnadjustedRollError",
    "ViopQualityReport",
    "assess_viop_quality",
    "build_continuous",
    "continuous_log_returns",
    "estimate_divergence",
    "generate_synthetic_viop",
    "load_contracts",
    "paired_block_bootstrap_delta",
]
