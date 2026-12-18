"""Reproducible comparison: Naive classic R/S (N=125, ddof=1, 0.40/0.60) vs calibrated bist-hurst-regime.

Reads local cached XU100 daily bars (populated by ``bist-hurst scan``) and prints
a reproducible cross-sectional summary plus THYAO and ASELS side-by-side examples.

Usage:
    python scripts/compare_naive_vs_calibrated.py
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from bist_hurst_regime.data.cache import DiskBarCache
from bist_hurst_regime.data.resample import resample_ohlcv
from bist_hurst_regime.scanner import HistoryStore
from bist_hurst_regime.universe import load_universe


def naive_classic_rs(closes: np.ndarray, window: int = 125, min_chunk: int = 8) -> float:
    """Reproduce classic uncalibrated R/S (ddof=1, forward-only non-overlapping chunks, clip [0,1])."""
    if len(closes) < window:
        return float("nan")
    tail = closes[-window:]
    r = np.diff(np.log(tail))
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 2 * min_chunk:
        return float("nan")
    max_chunk = n // 2
    sizes = np.unique(np.geomspace(min_chunk, max_chunk, num=30).astype(int))
    xs: list[float] = []
    ys: list[float] = []
    for s in sizes:
        n_chunks = n // int(s)
        if n_chunks < 1:
            continue
        vals: list[float] = []
        for i in range(n_chunks):
            seg = r[i * s : (i + 1) * s]
            dev = seg - np.mean(seg)
            cum = np.cumsum(dev)
            rng = float(np.max(cum) - np.min(cum))
            std = float(np.std(seg, ddof=1))
            if std > 1e-12:
                vals.append(rng / std)
        if vals:
            xs.append(float(np.log(s)))
            ys.append(float(np.log(np.mean(vals))))
    if len(xs) < 4:
        return float("nan")
    slope = float(np.polyfit(xs, ys, 1)[0])
    return float(np.clip(slope, 0.0, 1.0))


def naive_label(h: float) -> str:
    if not np.isfinite(h):
        return "NAN"
    if h > 0.60:
        return "STRONG_TREND"
    if h < 0.40:
        return "MEAN_REVERSION"
    return "RANDOM_WALK"


def main() -> None:
    cache = DiskBarCache()
    store = HistoryStore()
    latest = store.latest_scan()
    if latest is None:
        raise SystemExit("No persisted scan found. Run `bist-hurst scan --index XU100 --tf D,W` first.")

    uni = load_universe("XU100")
    cal_by_sym = {s.symbol: s for s in latest.signals if s.timeframe == "D"}

    naive_counts: Counter[str] = Counter()
    cal_counts: Counter[str] = Counter()
    naive_hs: list[float] = []
    cal_hs: list[float] = []
    spotlight: dict[str, tuple[float, str, float, float, str]] = {}

    for sym in uni.symbols:
        bars = cache.load(sym, "1d")
        sig = cal_by_sym.get(sym)
        if bars is None or sig is None:
            continue
        d_df = resample_ohlcv(bars.df, "D")
        closes = d_df["Close"].dropna().to_numpy(dtype=np.float64)
        h_naive = naive_classic_rs(closes, window=125)
        n_lbl = naive_label(h_naive)
        naive_counts[n_lbl] += 1
        cal_counts[sig.regime.value] += 1
        if np.isfinite(h_naive):
            naive_hs.append(h_naive)
        if np.isfinite(sig.h_dfa_corrected):
            cal_hs.append(sig.h_dfa_corrected)
        if sym in ("THYAO", "ASELS", "AKBNK", "GARAN", "ENJSA", "TRALT"):
            spotlight[sym] = (h_naive, n_lbl, sig.h_dfa_corrected, sig.z_dfa, sig.regime.value)

    total = sum(cal_counts.values())
    print(f"Matched XU100 Daily slice (scan_id={latest.scan_id}, as_of={latest.universe_as_of}, N_stocks={total})")
    print(f"Naive Classic R/S (N=125, ddof=1, 0.40/0.60): mean_H={np.mean(naive_hs):.3f} | counts={dict(naive_counts)}")
    print(f"Calibrated DFA-1+AL+Wild+Schmitt (N=250):     mean_H*={np.mean(cal_hs):.3f} | counts={dict(cal_counts)}")
    print("\nSpotlight examples:")
    for sym in ("THYAO", "ASELS", "AKBNK", "GARAN", "ENJSA", "TRALT"):
        if sym in spotlight:
            hn, nl, hc, zc, cl = spotlight[sym]
            print(f"  {sym:<6} | Naive R/S(125): H={hn:.3f} ({nl:<14}) | Calibrated(250): H*={hc:.3f} z={zc:+.2f} ({cl})")


if __name__ == "__main__":
    main()
