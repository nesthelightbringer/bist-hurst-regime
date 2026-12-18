"""JSON-safe serialization helpers for ScanResult and TickerProfile."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from ..core.null import lookup_gaussian_null
from ..core.regime import HysteresisConfig, Regime
from ..core.scales import ols_slope_r2
from ..data.calendar import BIST_CLOSE_CUTOFF, now_istanbul
from ..scanner.config import get_timeframe_spec
from ..scanner.scan import ScanResult, TickerProfile, TickerSignal
from ..universe.loader import Universe, load_universe


def json_safe(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats and numpy scalars into strict JSON-safe values."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [json_safe(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(x) for x in obj]
    return obj


def compute_pips(sig: TickerSignal) -> list[bool | None]:
    """Compute 3-estimator directional agreement pips [DFA*, R/S*, GHE2] vs 0.50."""
    h_ref = sig.h_dfa_corrected
    if not math.isfinite(h_ref) or abs(h_ref - 0.5) < 1e-12:
        return [None, None, None]
    ref_pos = h_ref > 0.5
    out: list[bool | None] = [True]
    for val in (sig.h_rs_al_corrected, sig.h_ghe_q2):
        if not math.isfinite(val):
            out.append(None)
        else:
            out.append((val > 0.5) == ref_pos)
    return out


def compute_bh_p_star(signals: tuple[TickerSignal, ...], fdr_q: float = 0.10) -> float | None:
    """Compute exact BH p-value cutoff ``p* = (k_max / m) * q`` (or ``(1/m)*q`` if none pass)."""
    p_vals: list[float] = []
    for s in signals:
        p = s.p_wild if s.p_wild is not None else s.p_gauss
        if p is not None and math.isfinite(p):
            p_vals.append(min(max(float(p), 0.0), 1.0))
    m = len(p_vals)
    if m == 0:
        return None
    sorted_p = sorted(p_vals)
    k_max = 0
    for k, pv in enumerate(sorted_p, start=1):
        if pv <= (k / m) * fdr_q:
            k_max = k
    eff_k = max(k_max, 1)
    return (eff_k / m) * fdr_q


def _is_scan_stale(signals: tuple[TickerSignal, ...], now: datetime | None = None) -> bool:
    dates = [s.bar_date[:10] for s in signals if len(s.bar_date) >= 10]
    if not dates:
        return True
    latest_bar = max(dates)
    ref = now_istanbul(now)
    # Expected last completed BIST trading day (Mon-Fri)
    target = ref.date() if ref.time() >= BIST_CLOSE_CUTOFF else (ref.date() - timedelta(days=1))
    while target.weekday() >= 5:
        target -= timedelta(days=1)
    # Allow 3 calendar days grace for Turkish public holidays
    latest_d = datetime.strptime(latest_bar, "%Y-%m-%d").date()
    return (target - latest_d).days > 3


def _tf_cell(sig: TickerSignal) -> dict[str, Any]:
    sigma0 = lookup_gaussian_null("dfa1", max(sig.n, 64)).sigma0
    p_used = sig.p_wild if sig.p_wild is not None else sig.p_gauss
    return {
        "bar_date": sig.bar_date,
        "n": sig.n,
        "h": sig.h_dfa_corrected,
        "h_raw": sig.h_dfa,
        "ci_lo": sig.ci_low,
        "ci_hi": sig.ci_high,
        "z": sig.z_dfa,
        "r2": sig.r2_dfa,
        "p_gauss": sig.p_gauss,
        "p_wild": sig.p_wild,
        "p_used": p_used,
        "q": sig.fdr_q,
        "fdr": sig.fdr_significant,
        "h_rs": sig.h_rs_al_corrected,
        "z_rs": sig.z_rs_al,
        "ghe1": sig.h_ghe_q1,
        "ghe2": sig.h_ghe_q2,
        "pips": compute_pips(sig),
        "agree": sig.estimators_agree,
        "regime": sig.regime.value,
        "prev_regime": sig.previous_regime.value if sig.previous_regime else None,
        "transitioned": sig.transitioned,
        "conf": sig.confidence.value,
        "conf_notes": list(sig.confidence_notes),
        "nom_sign": sig.nominal_sign,
        "rel_sign": sig.relative_sign,
        "dq": sig.dq_level.value,
        "dq_flags": list(sig.dq_flags),
        "warnings": list(sig.warnings),
        "sigma0": sigma0,
    }


def build_results_payload(
    result: ScanResult,
    *,
    universe: Universe | None = None,
    market: dict[str, object] | None = None,
    fdr_q: float = 0.10,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Serialize ``ScanResult`` into the grouped-by-symbol ``GET /api/results`` contract."""
    uni = universe or load_universe("XU100")
    meta_by_sym = {c.symbol: c for c in uni.constituents}

    grouped: dict[str, dict[str, Any]] = {}
    tfs_seen: set[str] = set()
    for sig in result.signals:
        tfs_seen.add(sig.timeframe)
        row = grouped.get(sig.symbol)
        if row is None:
            c = meta_by_sym.get(sig.symbol)
            row = {
                "symbol": sig.symbol,
                "name": c.name if c else sig.symbol,
                "main_sector": c.main_sector if c else "",
                "sub_sector": c.sub_sector if c else "",
                "xu030": c.xu030 if c else False,
                "xu050": c.xu050 if c else False,
                "tf": {},
            }
            grouped[sig.symbol] = row
        row["tf"][sig.timeframe] = _tf_cell(sig)

    rows = list(grouped.values())
    active_syms = 0
    fdr_syms = 0
    dq_syms = 0
    for row in rows:
        tf_vals = list(row["tf"].values())
        is_act = any(v["regime"] in ("PERSISTENT", "ANTI_PERSISTENT") for v in tf_vals)
        is_fdr = any(bool(v["fdr"]) for v in tf_vals)
        is_dq = any(v["dq"] == "low" for v in tf_vals)
        row["is_active"] = is_act
        row["has_fdr"] = is_fdr
        row["has_dq_low"] = is_dq
        if is_act:
            active_syms += 1
        if is_fdr:
            fdr_syms += 1
        if is_dq:
            dq_syms += 1

    # Empirical BH |z| cutoff across FDR-significant signals (if any)
    fdr_zs = [abs(s.z_dfa) for s in result.signals if s.fdr_significant and math.isfinite(s.z_dfa)]
    bh_z_empirical = min(fdr_zs) if fdr_zs else None

    payload = {
        "meta": {
            "scan_id": result.scan_id,
            "started_at": result.started_at,
            "universe_name": result.universe_name,
            "universe_as_of": result.universe_as_of,
            "timeframes": sorted(tfs_seen, key=lambda x: {"D": 0, "W": 1, "M": 2, "1H": 3}.get(x, 9)),
            "stale": _is_scan_stale(result.signals, now=now),
            "fdr_q": fdr_q,
            "bh_p_star": compute_bh_p_star(result.signals, fdr_q=fdr_q),
            "bh_z_empirical": bh_z_empirical,
            "warnings": list(result.warnings),
        },
        "counts": {
            "total": len(rows),
            "active": active_syms,
            "fdr": fdr_syms,
            "dq": dq_syms,
            "transitions": len(result.transitions),
        },
        "market": market,
        "rows": rows,
        "transitions": [t.to_dict() for t in result.transitions],
    }
    return json_safe(payload)  # type: ignore[no-any-return]


def _extract_transitions_from_history(
    dates: pd.DatetimeIndex,
    h_corr: np.ndarray,
    z_dfa: np.ndarray,
    regimes: list[Regime],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i in range(1, len(regimes)):
        if regimes[i] != regimes[i - 1]:
            out.append(
                {
                    "bar_date": dates[i].strftime("%Y-%m-%d"),
                    "from": regimes[i - 1].value,
                    "to": regimes[i].value,
                    "h": float(h_corr[i]),
                    "z": float(z_dfa[i]),
                }
            )
    out.reverse()
    return out


def build_ticker_payload(
    profile: TickerProfile,
    *,
    universe: Universe | None = None,
    hysteresis_cfg: HysteresisConfig | None = None,
) -> dict[str, Any]:
    """Serialize ``TickerProfile`` for ``GET /api/tickers/{sym}``."""
    uni = universe or load_universe("XU100")
    c = next((item for item in uni.constituents if item.symbol == profile.symbol), None)
    hyst = hysteresis_cfg or HysteresisConfig()

    sig_by_tf = {s.timeframe: s for s in profile.signals}
    tf_payloads: dict[str, Any] = {}

    for tf_label, sig in sig_by_tf.items():
        spec = get_timeframe_spec(tf_label)
        null_stats = lookup_gaussian_null("dfa1", max(sig.n, 64))
        est = profile.estimates.get(tf_label)
        hist_pair = profile.histories.get(tf_label)

        history_obj: dict[str, Any] = {
            "t": [],
            "dates": [],
            "h": [],
            "z": [],
            "ci_lo": [],
            "ci_hi": [],
            "h_rs": [],
            "reg": [],
        }
        transitions_list: list[dict[str, Any]] = []
        if hist_pair is not None:
            dates, roll = hist_pair
            if len(dates) > 0:
                unix_s = [int(ts.timestamp()) for ts in dates]
                history_obj = {
                    "t": unix_s,
                    "dates": [ts.strftime("%Y-%m-%d") for ts in dates],
                    "h": roll.h_dfa_corrected.tolist(),
                    "z": roll.z_dfa.tolist(),
                    "ci_lo": roll.ci_low.tolist(),
                    "ci_hi": roll.ci_high.tolist(),
                    "h_rs": roll.h_rs_al.tolist(),
                    "reg": [r.value for r in roll.regimes],
                }
                transitions_list = _extract_transitions_from_history(
                    dates, roll.h_dfa_corrected, roll.z_dfa, roll.regimes
                )

        fit_obj: dict[str, Any] = {
            "scales": [],
            "fluct": [],
            "slope": None,
            "intercept": None,
            "r2": sig.r2_dfa,
            "mu0": null_stats.mu0,
        }
        if est is not None and len(est.scales) > 0 and len(est.fluctuations) == len(est.scales):
            valid = np.isfinite(est.fluctuations) & (est.fluctuations > 0.0)
            slope_v: float | None = est.h
            intercept_v: float | None = None
            if int(np.sum(valid)) >= 2:
                sl, ic, _ = ols_slope_r2(
                    np.log(est.scales[valid].astype(np.float64)),
                    np.log(est.fluctuations[valid]),
                )
                slope_v = sl
                intercept_v = ic
            fit_obj = {
                "scales": [int(x) for x in est.scales.tolist()],
                "fluct": est.fluctuations.tolist(),
                "slope": slope_v,
                "intercept": intercept_v,
                "r2": est.r2,
                "mu0": null_stats.mu0,
            }

        tf_payloads[tf_label] = {
            "signal": _tf_cell(sig),
            "history": history_obj,
            "bands": {
                "sigma0": null_stats.sigma0,
                "mu0": null_stats.mu0,
                "z_enter": hyst.z_enter,
                "z_exit": hyst.z_exit,
                "effect_floor": hyst.effect_floor,
                "k_confirm": spec.k_confirm,
                "window": sig.n,
            },
            "fit": fit_obj,
            "estimators": {
                "h_dfa": sig.h_dfa_corrected,
                "h_dfa_raw": sig.h_dfa,
                "h_rs": sig.h_rs_al_corrected,
                "z_rs": sig.z_rs_al,
                "ghe1": sig.h_ghe_q1,
                "ghe2": sig.h_ghe_q2,
                "agree": sig.estimators_agree,
                "pips": compute_pips(sig),
            },
            "transitions": transitions_list[:20],
            "dq": {
                "level": sig.dq_level.value,
                "flags": list(sig.dq_flags),
            },
        }

    payload = {
        "symbol": profile.symbol,
        "name": c.name if c else profile.symbol,
        "main_sector": c.main_sector if c else "",
        "sub_sector": c.sub_sector if c else "",
        "xu030": c.xu030 if c else False,
        "xu050": c.xu050 if c else False,
        "timeframes": tf_payloads,
    }
    return json_safe(payload)  # type: ignore[no-any-return]
