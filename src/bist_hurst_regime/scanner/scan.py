"""Stateless, deterministic BIST100 Hurst regime scanner."""

from __future__ import annotations

import hashlib
import math
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any, cast

import numpy as np
import pandas as pd

from ..core.estimate import HurstResult, estimate_hurst
from ..core.regime import (
    Confidence,
    HysteresisConfig,
    Regime,
    benjamini_hochberg,
    classify_confidence,
    summarize_direction,
)
from ..core.rolling import RollingHurstResult, compute_rolling_hurst
from ..data.cache import CachedDataProvider, DiskBarCache
from ..data.calendar import now_istanbul
from ..data.fetch_control import fetch_hook
from ..data.provider import Bars, DataProvider, ProviderUnavailableError, normalize_bist_symbol
from ..data.quality import QualityLevel, assess_data_quality
from ..data.resample import extract_intraday_1h_returns, resample_ohlcv
from ..data.yahoo import YahooDataProvider
from ..universe.loader import BENCHMARK_SYMBOL, is_official_index, load_universe
from ..universe.updater import auto_refresh_universe
from .config import ScanConfig, get_timeframe_spec
from .store import HistoryStore


class ScanCancelledError(RuntimeError):
    """Raised by a progress callback to cooperatively cancel an in-flight scan."""


class _OfflineProvider:
    """Stub provider that always raises ``ProviderUnavailableError`` to trigger cache fallback."""

    def fetch_batch(
        self,
        symbols: list[str],
        *,
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
    ) -> dict[str, Bars]:
        raise ProviderUnavailableError("Market data fetch skipped (offline cache mode)")


def _clean_float(v: float | None) -> float | None:
    if v is None:
        return None
    return float(v) if math.isfinite(v) else None


def _opt_float(v: Any) -> float | None:
    if v is None:
        return None
    val = float(v)
    return val if math.isfinite(val) else None


def _req_float(v: Any) -> float:
    if v is None:
        return float("nan")
    return float(v)


def _derive_seed(base_seed: int, symbol: str, timeframe: str) -> int:
    h = hashlib.sha256(f"{base_seed}:{symbol}:{timeframe}".encode()).digest()
    return int.from_bytes(h[:4], "big")


@dataclass(frozen=True)
class TickerSignal:
    """Complete statistical & regime observation for one (symbol, timeframe) pair."""

    symbol: str
    timeframe: str
    bar_date: str
    n: int
    h_dfa: float
    h_dfa_corrected: float
    z_dfa: float
    ci_low: float
    ci_high: float
    r2_dfa: float
    p_gauss: float
    p_wild: float | None
    fdr_q: float | None
    fdr_significant: bool
    h_rs_al: float
    h_rs_al_corrected: float
    z_rs_al: float
    h_ghe_q1: float
    h_ghe_q2: float
    estimators_agree: bool
    regime: Regime
    previous_regime: Regime | None
    transitioned: bool
    confidence: Confidence
    confidence_notes: tuple[str, ...]
    nominal_mean: float
    nominal_t: float
    nominal_sign: str
    relative_mean: float | None
    relative_t: float | None
    relative_sign: str | None
    dq_level: QualityLevel
    dq_flags: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "bar_date": self.bar_date,
            "n": self.n,
            "h_dfa": _clean_float(self.h_dfa),
            "h_dfa_corrected": _clean_float(self.h_dfa_corrected),
            "z_dfa": _clean_float(self.z_dfa),
            "ci_low": _clean_float(self.ci_low),
            "ci_high": _clean_float(self.ci_high),
            "r2_dfa": _clean_float(self.r2_dfa),
            "p_gauss": _clean_float(self.p_gauss),
            "p_wild": _clean_float(self.p_wild),
            "fdr_q": _clean_float(self.fdr_q),
            "fdr_significant": self.fdr_significant,
            "h_rs_al": _clean_float(self.h_rs_al),
            "h_rs_al_corrected": _clean_float(self.h_rs_al_corrected),
            "z_rs_al": _clean_float(self.z_rs_al),
            "h_ghe_q1": _clean_float(self.h_ghe_q1),
            "h_ghe_q2": _clean_float(self.h_ghe_q2),
            "estimators_agree": self.estimators_agree,
            "regime": self.regime.value,
            "previous_regime": self.previous_regime.value if self.previous_regime else None,
            "transitioned": self.transitioned,
            "confidence": self.confidence.value,
            "confidence_notes": list(self.confidence_notes),
            "nominal_mean": _clean_float(self.nominal_mean),
            "nominal_t": _clean_float(self.nominal_t),
            "nominal_sign": self.nominal_sign,
            "relative_mean": _clean_float(self.relative_mean),
            "relative_t": _clean_float(self.relative_t),
            "relative_sign": self.relative_sign,
            "dq_level": self.dq_level.value,
            "dq_flags": list(self.dq_flags),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TickerSignal:
        prev_raw = d.get("previous_regime")
        return cls(
            symbol=str(d["symbol"]),
            timeframe=str(d["timeframe"]),
            bar_date=str(d["bar_date"]),
            n=int(d["n"]),
            h_dfa=_req_float(d.get("h_dfa")),
            h_dfa_corrected=_req_float(d.get("h_dfa_corrected")),
            z_dfa=_req_float(d.get("z_dfa")),
            ci_low=_req_float(d.get("ci_low")),
            ci_high=_req_float(d.get("ci_high")),
            r2_dfa=_req_float(d.get("r2_dfa")),
            p_gauss=_req_float(d.get("p_gauss")),
            p_wild=_opt_float(d.get("p_wild")),
            fdr_q=_opt_float(d.get("fdr_q")),
            fdr_significant=bool(d.get("fdr_significant", False)),
            h_rs_al=_req_float(d.get("h_rs_al")),
            h_rs_al_corrected=_req_float(d.get("h_rs_al_corrected")),
            z_rs_al=_req_float(d.get("z_rs_al")),
            h_ghe_q1=_req_float(d.get("h_ghe_q1")),
            h_ghe_q2=_req_float(d.get("h_ghe_q2")),
            estimators_agree=bool(d.get("estimators_agree", False)),
            regime=Regime(str(d["regime"])),
            previous_regime=Regime(str(prev_raw)) if prev_raw else None,
            transitioned=bool(d.get("transitioned", False)),
            confidence=Confidence(str(d["confidence"])),
            confidence_notes=tuple(str(x) for x in d.get("confidence_notes", [])),
            nominal_mean=_req_float(d.get("nominal_mean")),
            nominal_t=_req_float(d.get("nominal_t")),
            nominal_sign=str(d.get("nominal_sign", "FLAT")),
            relative_mean=_opt_float(d.get("relative_mean")),
            relative_t=_opt_float(d.get("relative_t")),
            relative_sign=str(d["relative_sign"]) if d.get("relative_sign") is not None else None,
            dq_level=QualityLevel(str(d["dq_level"])),
            dq_flags=tuple(str(x) for x in d.get("dq_flags", [])),
            warnings=tuple(str(x) for x in d.get("warnings", [])),
        )


@dataclass(frozen=True)
class Transition:
    """Bar-dated regime transition detected via stateless hysteresis replay."""

    bar_date: str
    symbol: str
    timeframe: str
    previous_regime: Regime
    new_regime: Regime
    h_dfa_corrected: float
    z_dfa: float
    confidence: Confidence

    def to_dict(self) -> dict[str, object]:
        return {
            "bar_date": self.bar_date,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "previous_regime": self.previous_regime.value,
            "new_regime": self.new_regime.value,
            "h_dfa_corrected": _clean_float(self.h_dfa_corrected),
            "z_dfa": _clean_float(self.z_dfa),
            "confidence": self.confidence.value,
        }


@dataclass(frozen=True)
class TickerProfile:
    """Multi-timeframe profile for a single ticker (replaces legacy X-Ray)."""

    symbol: str
    signals: tuple[TickerSignal, ...]
    histories: dict[str, tuple[pd.DatetimeIndex, RollingHurstResult]]
    estimates: dict[str, HurstResult] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScanResult:
    """Complete output of a RegimeScanner run."""

    scan_id: str
    started_at: str
    universe_name: str
    universe_as_of: str
    signals: tuple[TickerSignal, ...]
    transitions: tuple[Transition, ...]
    skipped: tuple[tuple[str, str, str], ...]
    warnings: tuple[str, ...]

    def to_dataframe(self) -> pd.DataFrame:
        if not self.signals:
            return cast(pd.DataFrame, pd.DataFrame())
        return cast(pd.DataFrame, pd.DataFrame([s.to_dict() for s in self.signals]))

    def to_dict(self) -> dict[str, object]:
        return {
            "scan_id": self.scan_id,
            "started_at": self.started_at,
            "universe_name": self.universe_name,
            "universe_as_of": self.universe_as_of,
            "signal_count": len(self.signals),
            "transition_count": len(self.transitions),
            "warnings": list(self.warnings),
            "signals": [s.to_dict() for s in self.signals],
            "transitions": [t.to_dict() for t in self.transitions],
            "skipped": [
                {"symbol": sym, "timeframe": tf, "reason": reason}
                for sym, tf, reason in self.skipped
            ],
        }


class RegimeScanner:
    """BIST100 Hurst Regime Scanner orchestrating fetch -> DQ -> estimate -> replay -> FDR."""

    def __init__(
        self,
        provider: DataProvider | None = None,
        *,
        store: HistoryStore | None = None,
        cache: DiskBarCache | None = None,
    ) -> None:
        self._raw_provider = provider
        self._store = store
        self._cache = cache

    def _get_provider(self, use_cache: bool, *, offline: bool = False) -> DataProvider:
        if offline:
            if not use_cache or self._raw_provider is not None:
                raise ProviderUnavailableError(
                    "Offline cache fallback requires disk cache without a custom provider"
                )
            return CachedDataProvider(_OfflineProvider(), cache=self._cache)
        base: DataProvider = self._raw_provider if self._raw_provider is not None else YahooDataProvider()
        if use_cache and self._raw_provider is None:
            return CachedDataProvider(base, cache=self._cache)
        return base

    @staticmethod
    def _drop_outdated(
        provider: DataProvider,
        bars: dict[str, Bars],
        interval: str,
    ) -> tuple[dict[str, Bars], frozenset[str]]:
        """Remove cached bars that may miss the last closed session after a failed refresh."""
        outdated: frozenset[str] = getattr(provider, "last_outdated", frozenset())
        if outdated and not (bars.keys() - outdated):
            raise ProviderUnavailableError(
                f"Could not refresh {interval} market data and the cached bars are out of date. "
                "Try again later, or pass allow_stale=True (--allow-stale in CLI) to use them."
            )
        return {s: b for s, b in bars.items() if s not in outdated}, outdated

    def run(
        self,
        config: ScanConfig | None = None,
        *,
        now: datetime | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
    ) -> ScanResult:
        cfg = config or ScanConfig()
        ref_now = now_istanbul(now)
        scan_id = uuid.uuid4().hex[:12]
        warnings_all: list[str] = []

        # Validate timeframes
        tf_specs = []
        for tf_label in cfg.timeframes:
            spec = get_timeframe_spec(tf_label)
            if spec.experimental and not cfg.allow_experimental:
                raise ValueError(
                    f"Timeframe '{spec.label}' is experimental; pass allow_experimental=True "
                    f"(or --experimental in CLI) to enable it."
                )
            tf_specs.append(spec)

        # Resolve symbols
        if cfg.symbols is not None:
            symbols = tuple(dict.fromkeys(normalize_bist_symbol(s) for s in cfg.symbols))
            uni_name = "CUSTOM"
            uni_as_of = ref_now.date().isoformat()
        else:
            if (
                self._raw_provider is None
                and now is None
                and cfg.auto_update_universe
                and is_official_index(cfg.index)
            ):
                def _universe_hook(_detail: str) -> None:
                    if progress_cb is not None:
                        progress_cb(0, 0, "universe:refresh")

                with fetch_hook(_universe_hook):
                    upd = auto_refresh_universe(today=ref_now.date())
                if upd.status == "failed":
                    as_of = str(upd.table.meta.get("as_of", ""))
                    warnings_all.append(f"universe_refresh_failed: using list as_of={as_of}")
                elif upd.diff is not None and upd.diff.has_membership_changes:
                    ordered_keys: list[str] = [
                        k for k in ("XU100", "XU050", "XU030") if k in upd.diff.indices
                    ]
                    ordered_keys.extend(k for k in upd.diff.indices if k not in ordered_keys)
                    parts = [
                        f"{idx} +{len(upd.diff.indices[idx].added)}/-{len(upd.diff.indices[idx].removed)}"
                        for idx in ordered_keys
                        if upd.diff.indices[idx].added or upd.diff.indices[idx].removed
                    ]
                    as_of = str(upd.table.meta.get("as_of", ""))
                    warnings_all.append(f"universe_updated: {', '.join(parts)} (as_of={as_of})")

            uni = load_universe(cfg.index, sector=cfg.sector, today=ref_now.date())
            symbols = uni.symbols
            uni_name = uni.name
            uni_as_of = uni.as_of
            if uni.stale_warning:
                warnings_all.append(uni.stale_warning)

        total_units = len(symbols) * len(tf_specs)
        done_units = 0

        provider = self._get_provider(cfg.use_cache)
        needed_intervals = sorted({s.base_interval for s in tf_specs})
        fetch_syms = list(symbols)
        if BENCHMARK_SYMBOL not in fetch_syms:
            fetch_syms.append(BENCHMARK_SYMBOL)

        def _make_fetch_hook(iv_label: str) -> Callable[[str], None]:
            last_detail = ""

            def _hook(detail: str) -> None:
                nonlocal last_detail
                if detail:
                    last_detail = detail
                if progress_cb is not None:
                    phase = f"fetch:{iv_label} {last_detail}" if last_detail else f"fetch:{iv_label}"
                    progress_cb(done_units, total_units, phase)

            return _hook

        bars_by_interval: dict[str, dict[str, Bars]] = {}
        outdated_by_interval: dict[str, frozenset[str]] = {}
        for iv in needed_intervals:
            if progress_cb is not None:
                progress_cb(done_units, total_units, f"fetch:{iv}")
            start_str = self._default_start_for_interval(iv, ref_now)
            with fetch_hook(_make_fetch_hook(iv)):
                bars_by_interval[iv] = provider.fetch_batch(fetch_syms, interval=iv, start=start_str)
            warnings_all.extend(getattr(provider, "last_warnings", ()))
            if not cfg.allow_stale:
                bars_by_interval[iv], outdated = self._drop_outdated(
                    provider, bars_by_interval[iv], iv
                )
                outdated_by_interval[iv] = outdated
                if outdated:
                    warnings_all.append(
                        f"stale_excluded:{iv}: {len(outdated)} outdated symbol(s) left out"
                    )

        if symbols and not any(
            (b := iv_map.get(sym)) is not None and not b.df.empty
            for iv_map in bars_by_interval.values()
            for sym in symbols
        ):
            raise ProviderUnavailableError(
                "Market data provider returned no bars for any requested symbol"
            )

        raw_signals: list[TickerSignal] = []
        skipped: list[tuple[str, str, str]] = []

        for spec in tf_specs:
            iv_map = bars_by_interval.get(spec.base_interval, {})
            bench_bars = iv_map.get(BENCHMARK_SYMBOL)
            bench_df = (
                resample_ohlcv(bench_bars.df, spec.label, now=ref_now)
                if bench_bars is not None and not bench_bars.df.empty
                else None
            )

            for sym in symbols:
                bars = iv_map.get(sym)
                if bars is None or bars.df.empty:
                    is_outdated = sym in outdated_by_interval.get(spec.base_interval, frozenset())
                    skipped.append((sym, spec.label, "stale_data" if is_outdated else "no_data"))
                else:
                    sig, _, _, skip_reason = self._evaluate_single(
                        sym=sym,
                        bars_df=bars.df,
                        bench_df=bench_df,
                        spec_label=spec.label,
                        cfg=cfg,
                        ref_now=ref_now,
                    )
                    if sig is None:
                        skipped.append((sym, spec.label, skip_reason or "insufficient_data"))
                    else:
                        raw_signals.append(sig)
                done_units += 1
                if progress_cb is not None:
                    progress_cb(done_units, total_units, f"eval:{sym}/{spec.label}")

        if progress_cb is not None:
            progress_cb(done_units, total_units, "fdr")

        # Apply Benjamini-Hochberg FDR across all signals in the scan
        p_for_fdr = [
            s.p_wild if s.p_wild is not None else s.p_gauss
            for s in raw_signals
        ]
        fdr_flags, fdr_qvals = benjamini_hochberg(p_for_fdr, q=cfg.fdr_q)

        final_signals: list[TickerSignal] = []
        transitions: list[Transition] = []
        for s, is_sig, qv in zip(raw_signals, fdr_flags, fdr_qvals, strict=True):
            updated = replace(
                s,
                fdr_q=qv if math.isfinite(qv) else None,
                fdr_significant=is_sig,
            )
            final_signals.append(updated)
            if updated.transitioned and updated.previous_regime is not None:
                transitions.append(
                    Transition(
                        bar_date=updated.bar_date,
                        symbol=updated.symbol,
                        timeframe=updated.timeframe,
                        previous_regime=updated.previous_regime,
                        new_regime=updated.regime,
                        h_dfa_corrected=updated.h_dfa_corrected,
                        z_dfa=updated.z_dfa,
                        confidence=updated.confidence,
                    )
                )

        result = ScanResult(
            scan_id=scan_id,
            started_at=ref_now.isoformat(timespec="seconds"),
            universe_name=uni_name,
            universe_as_of=uni_as_of,
            signals=tuple(final_signals),
            transitions=tuple(transitions),
            skipped=tuple(skipped),
            warnings=tuple(warnings_all),
        )

        if cfg.save_history:
            if progress_cb is not None:
                progress_cb(done_units, total_units, "save")
            if self._store is not None:
                self._store.save_scan(result)
            elif self._raw_provider is None:
                HistoryStore().save_scan(result)

        return result

    def analyze_ticker(
        self,
        symbol: str,
        *,
        timeframes: tuple[str, ...] = ("D", "W", "M"),
        config: ScanConfig | None = None,
        now: datetime | None = None,
        tail_bars: int | None = None,
        offline: bool = False,
    ) -> TickerProfile:
        """Deep multi-timeframe profile for a single ticker with rolling history."""
        sym = normalize_bist_symbol(symbol)
        base_cfg = config or ScanConfig()
        cfg = replace(base_cfg, symbols=(sym,), timeframes=timeframes, save_history=False)
        ref_now = now_istanbul(now)

        tf_specs = []
        for tf_label in timeframes:
            spec = get_timeframe_spec(tf_label)
            if spec.experimental and not cfg.allow_experimental:
                raise ValueError(
                    f"Timeframe '{spec.label}' is experimental; pass allow_experimental=True."
                )
            tf_specs.append(spec)

        warnings_all: list[str] = []
        provider = self._get_provider(cfg.use_cache, offline=offline)
        needed_intervals = sorted({s.base_interval for s in tf_specs})
        bars_by_iv: dict[str, dict[str, Bars]] = {}
        for iv in needed_intervals:
            start_str = self._default_start_for_interval(iv, ref_now, long_history=True)
            bars_by_iv[iv] = provider.fetch_batch([sym, BENCHMARK_SYMBOL], interval=iv, start=start_str)
            warnings_all.extend(getattr(provider, "last_warnings", ()))
            # offline=True is an explicit request for cached bars
            if not (cfg.allow_stale or offline):
                bars_by_iv[iv], _ = self._drop_outdated(provider, bars_by_iv[iv], iv)

        has_sym_bars = any(
            (b := iv_map.get(sym)) is not None and not b.df.empty
            for iv_map in bars_by_iv.values()
        )
        if not has_sym_bars:
            if offline or any(w.startswith("stale_cache:") for w in warnings_all):
                raise ProviderUnavailableError(f"No cached data available for {sym}")
            raise ProviderUnavailableError(f"Market data provider returned no data for {sym}")

        signals: list[TickerSignal] = []
        histories: dict[str, tuple[pd.DatetimeIndex, RollingHurstResult]] = {}
        estimates: dict[str, HurstResult] = {}

        for spec in tf_specs:
            iv_map = bars_by_iv.get(spec.base_interval, {})
            bars = iv_map.get(sym)
            if bars is None or bars.df.empty:
                continue
            bench_bars = iv_map.get(BENCHMARK_SYMBOL)
            bench_df = (
                resample_ohlcv(bench_bars.df, spec.label, now=ref_now)
                if bench_bars is not None and not bench_bars.df.empty
                else None
            )
            sig, roll_tuple, est, _ = self._evaluate_single(
                sym=sym,
                bars_df=bars.df,
                bench_df=bench_df,
                spec_label=spec.label,
                cfg=cfg,
                ref_now=ref_now,
                full_history=(tail_bars is None),
                history_tail_bars=tail_bars,
            )
            if sig is not None:
                signals.append(sig)
            if roll_tuple is not None:
                histories[spec.label] = roll_tuple
            if est is not None:
                estimates[spec.label] = est

        return TickerProfile(
            symbol=sym,
            signals=tuple(signals),
            histories=histories,
            estimates=estimates,
            warnings=tuple(warnings_all),
        )

    def _evaluate_single(
        self,
        *,
        sym: str,
        bars_df: pd.DataFrame,
        bench_df: pd.DataFrame | None,
        spec_label: str,
        cfg: ScanConfig,
        ref_now: datetime,
        full_history: bool = False,
        history_tail_bars: int | None = None,
    ) -> tuple[
        TickerSignal | None,
        tuple[pd.DatetimeIndex, RollingHurstResult] | None,
        HurstResult | None,
        str | None,
    ]:
        spec = get_timeframe_spec(spec_label)
        window = cfg.window_override or spec.default_window
        min_n = min(spec.min_n, window)
        hyst_cfg = HysteresisConfig(
            z_enter=cfg.hysteresis.z_enter,
            z_exit=cfg.hysteresis.z_exit,
            effect_floor=cfg.hysteresis.effect_floor,
            z_rs_confirm=cfg.hysteresis.z_rs_confirm,
            k_confirm=spec.k_confirm,
        )

        tf_df = resample_ohlcv(bars_df, spec.label, now=ref_now)
        if tf_df.empty:
            return None, None, None, "no_closed_bars"

        if spec.label == "1H":
            returns, ret_idx = extract_intraday_1h_returns(tf_df)
            dq = assess_data_quality(tf_df, timeframe="1H", window_bars=window + 1)
        else:
            clean = tf_df.dropna(subset=["Close"])
            if len(clean) < 2:
                return None, None, None, "insufficient_bars"
            closes = clean["Close"].to_numpy(dtype=np.float64)
            if np.any(closes <= 0.0) or np.any(~np.isfinite(closes)):
                return None, None, None, "invalid_prices"
            returns = np.diff(np.log(closes))
            ret_idx = pd.DatetimeIndex(clean.index[1:])
            dq = assess_data_quality(clean, timeframe=spec.label, window_bars=window + 1)

        if len(returns) < window:
            if not cfg.force_short_window or len(returns) < min_n:
                return None, None, None, f"insufficient_returns:{len(returns)}<{window}"
            eff_window = len(returns)
        else:
            eff_window = window

        tail_returns = returns[-eff_window:]
        tail_dates = ret_idx[-eff_window:]
        bar_date = tail_dates[-1].strftime("%Y-%m-%d" if spec.label != "1H" else "%Y-%m-%d %H:%M")

        seed = _derive_seed(cfg.seed, sym, spec.label)
        est = estimate_hurst(
            tail_returns,
            is_returns=True,
            null_mode=cfg.null_mode,
            n_boot=cfg.n_boot,
            seed=seed,
            min_n=min_n,
            force=cfg.force_short_window or spec.low_precision_default,
        )

        if history_tail_bars is not None:
            tail_len: int | None = history_tail_bars
        elif full_history:
            tail_len = None
        else:
            tail_len = cfg.replay_history_bars + spec.k_confirm
        rolling = compute_rolling_hurst(
            returns,
            window=eff_window,
            step=1,
            tail_bars=tail_len,
            hysteresis_cfg=hyst_cfg,
        )
        roll_dates = ret_idx[rolling.end_indices] if len(rolling.end_indices) > 0 else pd.DatetimeIndex([])

        if not dq.ok or not math.isfinite(est.h):
            regime = Regime.INSUFFICIENT
            prev_regime: Regime | None = None
            transitioned = False
        elif len(rolling.regimes) >= 2:
            regime = rolling.regimes[-1]
            prev_regime = rolling.regimes[-2]
            transitioned = prev_regime != regime
        elif len(rolling.regimes) == 1:
            regime = rolling.regimes[-1]
            prev_regime = None
            transitioned = False
        else:
            regime = Regime.INSUFFICIENT
            prev_regime = None
            transitioned = False

        # Benchmark-relative direction over aligned return dates (>=95% date overlap)
        bench_ret: np.ndarray | None = None
        dir_returns = tail_returns
        if bench_df is not None and not bench_df.empty and spec.label != "1H":
            b_clean = bench_df.dropna(subset=["Close"])
            if len(b_clean) >= 2:
                b_ret_s = pd.Series(
                    np.diff(np.log(b_clean["Close"].to_numpy(dtype=np.float64))),
                    index=b_clean.index[1:],
                )
                aligned = b_ret_s.reindex(tail_dates)
                valid_mask = aligned.notna().to_numpy()
                if len(valid_mask) >= 10 and float(np.mean(valid_mask)) >= 0.95:
                    dir_returns = tail_returns[valid_mask]
                    bench_ret = aligned.to_numpy(dtype=np.float64)[valid_mask]

        direction = summarize_direction(dir_returns, bench_ret)
        confidence, conf_notes = classify_confidence(
            regime=regime,
            z_dfa=est.z,
            p_wild=est.p_wild,
            estimators_agree=est.estimators_agree_sign,
            dq_ok=dq.ok,
        )

        warns = list(est.warnings)
        if spec.low_precision_default and "low_precision" not in " ".join(warns):
            warns.append("low_precision:monthly_horizon")
        if spec.experimental:
            warns.append("experimental_timeframe")

        sig = TickerSignal(
            symbol=sym,
            timeframe=spec.label,
            bar_date=bar_date,
            n=est.n,
            h_dfa=est.h,
            h_dfa_corrected=est.h_corrected,
            z_dfa=est.z,
            ci_low=est.ci_low,
            ci_high=est.ci_high,
            r2_dfa=est.r2,
            p_gauss=est.p_gauss,
            p_wild=est.p_wild,
            fdr_q=None,
            fdr_significant=False,
            h_rs_al=est.h_rs_al,
            h_rs_al_corrected=est.h_rs_al_corrected,
            z_rs_al=est.z_rs_al,
            h_ghe_q1=est.h_ghe_q1,
            h_ghe_q2=est.h_ghe_q2,
            estimators_agree=est.estimators_agree_sign,
            regime=regime,
            previous_regime=prev_regime,
            transitioned=transitioned,
            confidence=confidence,
            confidence_notes=conf_notes,
            nominal_mean=direction.nominal_mean,
            nominal_t=direction.nominal_t,
            nominal_sign=direction.nominal_sign,
            relative_mean=direction.relative_mean,
            relative_t=direction.relative_t,
            relative_sign=direction.relative_sign,
            dq_level=dq.level,
            dq_flags=dq.flags,
            warnings=tuple(warns),
        )
        return sig, (roll_dates, rolling), est, None

    @staticmethod
    def _default_start_for_interval(
        interval: str,
        ref_now: datetime,
        *,
        long_history: bool = False,
    ) -> str:
        if interval.lower() == "1h":
            return (ref_now - timedelta(days=720)).strftime("%Y-%m-%d")
        years = 14 if long_history else 6
        return (ref_now - timedelta(days=365 * years)).strftime("%Y-%m-%d")
