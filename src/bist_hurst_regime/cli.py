"""Command-line interface for bist-hurst-regime (``bist-hurst``)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pandas as pd

from .core.estimate import estimate_hurst
from .core.regime import Regime
from .scanner import RegimeScanner, ScanConfig, ScanResult, export_csv, export_json
from .universe.loader import (
    check_universe_integrity,
    load_active_table,
    load_universe,
    needs_universe_refresh,
)
from .universe.updater import UniverseUpdateError, update_universe
from .validation import format_validation_markdown, run_validation_suite


def _fmt_num(val: float | None, fmt: str = ".3f") -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return format(val, fmt)


def _json_num(val: float | None) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return float(val)


def _print_scan_table(result: ScanResult) -> None:
    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        table = Table(
            title=(
                f"BIST Hurst Regime Scan | {result.universe_name} "
                f"(as_of={result.universe_as_of}) | Signals={len(result.signals)}"
            ),
            show_lines=False,
        )
        for col, just in (
            ("Symbol", "left"),
            ("TF", "center"),
            ("Bar Date", "center"),
            ("H*(DFA)", "right"),
            ("95% CI", "center"),
            ("z", "right"),
            ("p_wild", "right"),
            ("FDR", "center"),
            ("R/S*", "right"),
            ("GHE2", "right"),
            ("Regime", "left"),
            ("Conf", "center"),
            ("Rel XU100", "center"),
            ("DQ", "center"),
        ):
            table.add_column(col, justify=just)  # type: ignore[arg-type]

        style_map = {
            Regime.PERSISTENT: "bold yellow",
            Regime.ANTI_PERSISTENT: "bold cyan",
            Regime.NO_MEMORY: "dim",
            Regime.INSUFFICIENT: "bold red",
        }
        for s in result.signals:
            ci_str = f"[{_fmt_num(s.ci_low, '.2f')}, {_fmt_num(s.ci_high, '.2f')}]"
            reg_style = style_map.get(s.regime, "")
            table.add_row(
                s.symbol,
                s.timeframe,
                s.bar_date,
                _fmt_num(s.h_dfa_corrected, ".3f"),
                ci_str,
                _fmt_num(s.z_dfa, "+.2f"),
                _fmt_num(s.p_wild, ".3f"),
                "YES" if s.fdr_significant else "-",
                _fmt_num(s.h_rs_al_corrected, ".3f"),
                _fmt_num(s.h_ghe_q2, ".3f"),
                f"[{reg_style}]{s.regime.value}[/{reg_style}]" if reg_style else s.regime.value,
                s.confidence.value,
                s.relative_sign or "-",
                s.dq_level.value,
            )
        console.print(table)
        if result.transitions:
            console.print(f"\nTransitions ({len(result.transitions)}):")
            for t in result.transitions:
                console.print(
                    f"  {t.bar_date} | {t.symbol} | {t.timeframe} | "
                    f"{t.previous_regime.value} -> {t.new_regime.value} "
                    f"(H*={_fmt_num(t.h_dfa_corrected)}, z={_fmt_num(t.z_dfa, '+.2f')})"
                )
        for w in result.warnings:
            console.print(f"[yellow]WARNING:[/yellow] {w}")
        return
    except ImportError:
        pass

    # Plain-text fallback
    print(
        f"BIST Hurst Regime Scan | {result.universe_name} "
        f"(as_of={result.universe_as_of}) | Signals={len(result.signals)}"
    )
    header = (
        f"{'Symbol':<8} {'TF':<3} {'BarDate':<10} {'H*':>6} {'z':>6} "
        f"{'p_wild':>6} {'FDR':<3} {'RS*':>6} {'GHE2':>6} {'Regime':<15} {'Conf':<6} {'DQ':<4}"
    )
    print(header)
    print("-" * len(header))
    for s in result.signals:
        print(
            f"{s.symbol:<8} {s.timeframe:<3} {s.bar_date:<10} "
            f"{_fmt_num(s.h_dfa_corrected):>6} {_fmt_num(s.z_dfa, '+.2f'):>6} "
            f"{_fmt_num(s.p_wild):>6} {'Y' if s.fdr_significant else '-':<3} "
            f"{_fmt_num(s.h_rs_al_corrected):>6} {_fmt_num(s.h_ghe_q2):>6} "
            f"{s.regime.value:<15} {s.confidence.value:<6} {s.dq_level.value:<4}"
        )


def _cmd_scan(args: argparse.Namespace) -> int:
    tfs = tuple(t.strip().upper() for t in args.tf.split(",") if t.strip())
    symbols: tuple[str, ...] | None = None
    index_arg = args.index

    if args.tickers:
        symbols = tuple(t.strip().upper() for t in args.tickers.split(",") if t.strip())
    elif args.universe_file:
        index_arg = args.universe_file

    cfg = ScanConfig(
        index=index_arg,
        symbols=symbols,
        sector=args.sector,
        timeframes=tfs,
        window_override=args.window,
        null_mode=args.null,
        n_boot=args.n_boot,
        allow_experimental=args.experimental,
        use_cache=not args.no_cache,
        save_history=not args.no_save,
        auto_update_universe=not args.no_universe_update,
        allow_stale=args.allow_stale,
    )
    scanner = RegimeScanner()
    result = scanner.run(cfg)

    if args.out:
        out_path = Path(args.out)
        if args.format == "csv" or out_path.suffix.lower() == ".csv":
            export_csv(result, out_path)
        else:
            export_json(result, out_path)
        print(f"Saved scan results to {out_path}")

    if args.format == "json":
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    elif args.format == "csv":
        print(result.to_dataframe().to_csv(index=False))
    else:
        _print_scan_table(result)
    return 0


def _cmd_ticker(args: argparse.Namespace) -> int:
    tfs = tuple(t.strip().upper() for t in args.tf.split(",") if t.strip())
    cfg = ScanConfig(
        timeframes=tfs,
        window_override=args.window,
        null_mode=args.null,
        n_boot=args.n_boot,
        allow_experimental=args.experimental,
        use_cache=not args.no_cache,
        save_history=False,
        allow_stale=args.allow_stale,
    )
    scanner = RegimeScanner()
    profile = scanner.analyze_ticker(args.symbol, timeframes=tfs, config=cfg)

    if args.format == "json":
        payload: dict[str, object] = {
            "symbol": profile.symbol,
            "signals": [s.to_dict() for s in profile.signals],
        }
        if args.history:
            hist_out: dict[str, list[dict[str, object]]] = {}
            for tf_label, (dates, roll) in profile.histories.items():
                tail = min(args.history_bars, len(dates))
                hist_out[tf_label] = [
                    {
                        "date": dates[-tail + i].strftime("%Y-%m-%d"),
                        "h_dfa_corrected": _fmt_num(float(roll.h_dfa_corrected[-tail + i]), ".4f"),
                        "z_dfa": _fmt_num(float(roll.z_dfa[-tail + i]), "+.2f"),
                        "regime": roll.regimes[-tail + i].value,
                    }
                    for i in range(tail)
                ]
            payload["history"] = hist_out
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    fake_scan = ScanResult(
        scan_id="profile",
        started_at="",
        universe_name=profile.symbol,
        universe_as_of="-",
        signals=profile.signals,
        transitions=(),
        skipped=(),
        warnings=profile.warnings,
    )
    _print_scan_table(fake_scan)

    if args.history:
        for tf_label, (dates, roll) in profile.histories.items():
            tail = min(args.history_bars, len(dates))
            if tail == 0:
                continue
            print(f"\nRecent rolling history [{profile.symbol} | {tf_label}] (last {tail} bars):")
            for i in range(tail):
                idx = -tail + i
                print(
                    f"  {dates[idx].strftime('%Y-%m-%d')} | "
                    f"H*={_fmt_num(float(roll.h_dfa_corrected[idx]), '.3f')} | "
                    f"CI=[{_fmt_num(float(roll.ci_low[idx]), '.2f')}, {_fmt_num(float(roll.ci_high[idx]), '.2f')}] | "
                    f"z={_fmt_num(float(roll.z_dfa[idx]), '+.2f')} | {roll.regimes[idx].value}"
                )
    return 0


def _cmd_estimate(args: argparse.Namespace) -> int:
    path = Path(args.csv)
    if not path.exists():
        print(f"ERROR: CSV file not found: {path}", file=sys.stderr)
        return 2

    df = pd.read_csv(path)
    if args.column not in df.columns:
        print(
            f"ERROR: Column '{args.column}' not found in {path}. Available: {list(df.columns)}",
            file=sys.stderr,
        )
        return 2

    series = df[args.column].dropna().to_numpy(dtype=float)
    if args.window is not None and len(series) > args.window + (0 if args.is_returns else 1):
        series = series[-(args.window + (0 if args.is_returns else 1)) :]

    res = estimate_hurst(
        series,
        is_returns=args.is_returns,
        null_mode=args.null,
        n_boot=args.n_boot,
        force=args.force,
    )
    payload: dict[str, object] = {
        "n": res.n,
        "h_dfa": res.h,
        "h_dfa_corrected": res.h_corrected,
        "z_dfa": res.z,
        "ci_95": [res.ci_low, res.ci_high],
        "r2_dfa": res.r2,
        "p_gauss": res.p_gauss,
        "p_wild": res.p_wild,
        "h_rs_al": res.h_rs_al,
        "h_rs_al_corrected": res.h_rs_al_corrected,
        "z_rs_al": res.z_rs_al,
        "h_ghe_q1": res.h_ghe_q1,
        "h_ghe_q2": res.h_ghe_q2,
        "estimators_agree": res.estimators_agree_sign,
        "warnings": list(res.warnings),
    }

    diag_lo = None
    diag_gph = None
    diag_lw = None
    if args.diagnostics:
        import numpy as np

        from .core.lo_rs import estimate_lo_rs
        from .core.returns import prices_to_log_returns
        from .core.spectral import estimate_gph, estimate_local_whittle

        try:
            diag_returns = series if args.is_returns else prices_to_log_returns(series)
        except ValueError:
            diag_returns = np.array([], dtype=np.float64)

        diag_lo = estimate_lo_rs(diag_returns)
        diag_gph = estimate_gph(diag_returns)
        diag_lw = estimate_local_whittle(diag_returns)
        payload["diagnostics"] = {
            "lo_rs": {
                "v_stat": _json_num(diag_lo.v_stat),
                "q_lag": diag_lo.q_lag,
                "p_value": _json_num(diag_lo.p_value),
                "sigma_q": _json_num(diag_lo.sigma_q),
                "n": diag_lo.n,
                "warnings": list(diag_lo.warnings),
            },
            "gph": {
                "d": _json_num(diag_gph.d),
                "h": _json_num(diag_gph.h),
                "bandwidth": diag_gph.bandwidth,
                "se": _json_num(diag_gph.se),
                "se_asymptotic": _json_num(diag_gph.se_asymptotic),
                "ci_95": [_json_num(diag_gph.ci_low), _json_num(diag_gph.ci_high)],
                "p_value": _json_num(diag_gph.p_value),
                "n": diag_gph.n,
                "warnings": list(diag_gph.warnings),
            },
            "local_whittle": {
                "d": _json_num(diag_lw.d),
                "h": _json_num(diag_lw.h),
                "bandwidth": diag_lw.bandwidth,
                "se": _json_num(diag_lw.se),
                "se_asymptotic": _json_num(diag_lw.se_asymptotic),
                "ci_95": [_json_num(diag_lw.ci_low), _json_num(diag_lw.ci_high)],
                "p_value": _json_num(diag_lw.p_value),
                "n": diag_lw.n,
                "warnings": list(diag_lw.warnings),
            },
        }

    if args.format == "json":
        if args.diagnostics:
            # Sanitize all non-finite floats to strict JSON null when diagnostics are requested.
            clean_payload: dict[str, object] = {
                k: (
                    _json_num(v)
                    if isinstance(v, float)
                    else ([_json_num(x) if isinstance(x, float) else x for x in v] if isinstance(v, list) else v)
                )
                for k, v in payload.items()
            }
            print(json.dumps(clean_payload, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"File           : {path} (col={args.column}, N={res.n})")
        print(
            f"DFA-1          : H*={_fmt_num(res.h_corrected, '.4f')} (raw={_fmt_num(res.h, '.4f')}, "
            f"95% CI=[{_fmt_num(res.ci_low, '.3f')}, {_fmt_num(res.ci_high, '.3f')}], R2={_fmt_num(res.r2, '.3f')})"
        )
        print(
            f"Significance   : z={_fmt_num(res.z, '+.2f')}, p_gauss={_fmt_num(res.p_gauss, '.4f')}, "
            f"p_wild={_fmt_num(res.p_wild, '.4f')}"
        )
        print(
            f"Anis-Lloyd R/S : H*={_fmt_num(res.h_rs_al_corrected, '.4f')} "
            f"(raw_AL={_fmt_num(res.h_rs_al, '.4f')}, z={_fmt_num(res.z_rs_al, '+.2f')})"
        )
        print(
            f"GHE (demeaned) : H(1)={_fmt_num(res.h_ghe_q1, '.4f')}, H(2)={_fmt_num(res.h_ghe_q2, '.4f')} "
            f"| Agree={res.estimators_agree_sign}"
        )
        if diag_lo is not None and diag_gph is not None and diag_lw is not None:
            print(
                f"Lo Mod R/S     : V_q={_fmt_num(diag_lo.v_stat, '.4f')} (q={diag_lo.q_lag}, "
                f"p={_fmt_num(diag_lo.p_value, '.4f')})"
            )
            print(
                f"GPH Spectral   : d={_fmt_num(diag_gph.d, '+.4f')}, H={_fmt_num(diag_gph.h, '.4f')} "
                f"(m={diag_gph.bandwidth}, se={_fmt_num(diag_gph.se, '.4f')}, "
                f"p={_fmt_num(diag_gph.p_value, '.4f')})"
            )
            print(
                f"Local Whittle  : d={_fmt_num(diag_lw.d, '+.4f')}, H={_fmt_num(diag_lw.h, '.4f')} "
                f"(m={diag_lw.bandwidth}, se={_fmt_num(diag_lw.se, '.4f')}, "
                f"p={_fmt_num(diag_lw.p_value, '.4f')})"
            )
        if res.warnings:
            print(f"Warnings       : {', '.join(res.warnings)}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    if args.suite == "memory":
        from .validation import format_memory_validation_markdown, run_memory_validation

        m_paths = 200 if args.quick else args.m
        mem_rows = run_memory_validation(m=m_paths)
        print(format_memory_validation_markdown(mem_rows))
        return 0

    rows = run_validation_suite(n=args.n, m=args.m, quick=args.quick)
    print(format_validation_markdown(rows))
    failed = [r for r in rows if not r.passed]
    if failed:
        print(f"\nFAILED scenarios: {len(failed)}/{len(rows)}", file=sys.stderr)
        return 1
    print(f"\nALL {len(rows)}/{len(rows)} VALIDATION SCENARIOS PASSED.")
    return 0


def _cmd_viop_roll(args: argparse.Namespace) -> int:
    from .viop.continuous import RollRule, build_continuous
    from .viop.contracts import load_contracts
    from .viop.quality import assess_viop_quality

    chain = load_contracts(args.contracts, underlying=args.underlying)
    rule = RollRule(
        kind=args.rule,
        roll_days_before_expiry=args.roll_days,
        crossover_metric=args.crossover_metric,
    )
    cc = build_continuous(
        chain,
        rule=rule,
        adjustment=args.adjust,
        price_field=args.price_field,
    )
    dq = assess_viop_quality(chain, cc)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cc.df.to_csv(out_path, index_label="Date")

    start = pd.Timestamp(cc.df.index[0]).date().isoformat() if len(cc.df) > 0 else ""
    end = pd.Timestamp(cc.df.index[-1]).date().isoformat() if len(cc.df) > 0 else ""

    payload: dict[str, object] = {
        "underlying": cc.underlying,
        "n_bars": int(len(cc.df)),
        "start": start,
        "end": end,
        "adjustment": cc.adjustment,
        "price_field": cc.price_field,
        "rule": {
            "kind": cc.rule.kind,
            "roll_days_before_expiry": cc.rule.roll_days_before_expiry,
            "crossover_metric": cc.rule.crossover_metric,
        },
        "n_contracts": len(chain),
        "contracts": [b.spec.contract_code for b in chain],
        "n_rolls": len(cc.rolls),
        "rolls": [
            {
                "roll_date": r.roll_date.isoformat(),
                "from_contract": r.from_contract,
                "to_contract": r.to_contract,
                "from_price": _json_num(r.from_price),
                "to_price": _json_num(r.to_price),
                "ratio_factor": _json_num(r.ratio_factor),
                "diff_offset": _json_num(r.diff_offset),
                "reason": r.reason,
            }
            for r in cc.rolls
        ],
        "quality": {
            "level": dq.level.value,
            "flags": list(dq.flags),
            "expired_contracts": list(dq.expired_contracts),
            "missing_overlap_dates": list(dq.missing_overlap_dates),
            "roll_jump_dates": list(dq.roll_jump_dates),
            "max_roll_jump": _json_num(dq.max_roll_jump),
            "illiquid_ratio": _json_num(dq.illiquid_ratio),
        },
        "warnings": list(cc.warnings),
        "out": str(args.out) if args.out else None,
    }

    if args.format == "json":
        print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
        return 0

    print(f"VİOP Continuous Contract : {cc.underlying}")
    print(
        f"Range / Bars             : {start} .. {end} ({len(cc.df)} bars, {len(chain)} contracts)"
    )
    print(
        f"Roll Rule / Adjustment   : {cc.rule.kind} (days={cc.rule.roll_days_before_expiry}, "
        f"metric={cc.rule.crossover_metric}) | adjust={cc.adjustment} | field={cc.price_field}"
    )
    dq_flags_str = ", ".join(dq.flags) if dq.flags else "none"
    print(
        f"Data Quality             : {dq.level.value.upper()} "
        f"(flags={dq_flags_str}, illiquid={dq.illiquid_ratio:.1%}, "
        f"max_roll_jump={_fmt_num(dq.max_roll_jump, '.2e')})"
    )
    if cc.rolls:
        print(f"Rolls ({len(cc.rolls)}):")
        for r in cc.rolls:
            print(
                f"  {r.roll_date.isoformat()} | {r.from_contract} -> {r.to_contract} | "
                f"P_out={_fmt_num(r.from_price, '.4f')} P_in={_fmt_num(r.to_price, '.4f')} | "
                f"ratio={_fmt_num(r.ratio_factor, '.6f')} diff={_fmt_num(r.diff_offset, '+.4f')} | {r.reason}"
            )
    else:
        print("Rolls                    : 0")
    if cc.warnings:
        print(f"Warnings                 : {', '.join(cc.warnings)}")
    if args.out:
        print(f"Saved continuous series to {args.out}")
    return 0


def _read_spot_csv(
    path: Path, *, spot_column: str, spot_raw_column: str | None
) -> tuple[pd.Series, pd.Series | None]:
    if not path.exists():
        raise FileNotFoundError(f"Spot CSV file not found: {path}")
    df = pd.read_csv(path)
    date_col = next((c for c in df.columns if c == "Date"), None)
    if date_col is None:
        date_col = next((c for c in df.columns if c.lower() == "date"), None)
    if date_col is None:
        raise ValueError(f"Spot CSV {path} must contain a 'Date' column; found {list(df.columns)}")
    if spot_column not in df.columns:
        raise ValueError(
            f"Spot column '{spot_column}' not found in {path}; available: {list(df.columns)}"
        )
    if spot_raw_column is not None and spot_raw_column not in df.columns:
        raise ValueError(
            f"Spot raw column '{spot_raw_column}' not found in {path}; available: {list(df.columns)}"
        )

    dates = pd.to_datetime(df[date_col], errors="raise")
    spot_close = pd.Series(
        pd.to_numeric(df[spot_column], errors="raise").to_numpy(dtype=float),
        index=dates,
        name=spot_column,
    )
    spot_raw: pd.Series | None = None
    if spot_raw_column is not None:
        spot_raw = pd.Series(
            pd.to_numeric(df[spot_raw_column], errors="raise").to_numpy(dtype=float),
            index=dates,
            name=spot_raw_column,
        )
    return spot_close, spot_raw


def _cmd_viop_divergence(args: argparse.Namespace) -> int:
    from .viop.continuous import RollRule, build_continuous
    from .viop.contracts import load_contracts
    from .viop.divergence import estimate_divergence
    from .viop.quality import assess_viop_quality

    spot_close, spot_raw = _read_spot_csv(
        Path(args.spot),
        spot_column=args.spot_column,
        spot_raw_column=args.spot_raw_column,
    )
    chain = load_contracts(args.futures, underlying=args.underlying)
    rule = RollRule(
        kind=args.rule,
        roll_days_before_expiry=args.roll_days,
        crossover_metric=args.crossover_metric,
    )
    cc = build_continuous(
        chain,
        rule=rule,
        adjustment=args.adjust,
        price_field=args.price_field,
    )
    dq = assess_viop_quality(chain, cc)
    div = estimate_divergence(
        spot_close,
        cc,
        spot_raw=spot_raw,
        window=args.window,
        n_boot=args.n_boot,
        block_length=args.block_length,
        seed=args.seed,
    )

    payload: dict[str, object] = {
        "underlying": div.underlying,
        "n": div.n,
        "start": div.start,
        "end": div.end,
        "h_spot": _json_num(div.h_spot),
        "h_futures": _json_num(div.h_futures),
        "delta_h": _json_num(div.delta_h),
        "ci_95": [_json_num(div.ci_low), _json_num(div.ci_high)],
        "ci_low": _json_num(div.ci_low),
        "ci_high": _json_num(div.ci_high),
        "p_value": _json_num(div.p_value),
        "block_length": div.block_length,
        "n_boot": div.n_boot,
        "seed": div.seed,
        "return_corr": _json_num(div.return_corr),
        "mean_log_basis": _json_num(div.mean_log_basis),
        "mean_annualized_basis": _json_num(div.mean_annualized_basis),
        "adjustment": cc.adjustment,
        "price_field": cc.price_field,
        "n_rolls": len(cc.rolls),
        "quality": {
            "level": dq.level.value,
            "flags": list(dq.flags),
        },
        "warnings": list(div.warnings),
    }

    if args.format == "json":
        print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
        return 0

    print(f"VİOP Spot-Futures Divergence : {div.underlying} (N={div.n}, {div.start} .. {div.end})")
    print(
        f"Hurst (DFA-1*)               : H*_spot={_fmt_num(div.h_spot, '.4f')} | "
        f"H*_fut={_fmt_num(div.h_futures, '.4f')} | Delta H*={_fmt_num(div.delta_h, '+.4f')}"
    )
    print(
        f"Paired Block Bootstrap       : 95% CI=[{_fmt_num(div.ci_low, '+.4f')}, "
        f"{_fmt_num(div.ci_high, '+.4f')}] | p={_fmt_num(div.p_value, '.4f')} "
        f"(L={div.block_length}, B={div.n_boot}, seed={div.seed})"
    )
    print(
        f"Correlation & Raw Basis      : corr={_fmt_num(div.return_corr, '.4f')} | "
        f"mean_log_basis={_fmt_num(div.mean_log_basis, '+.4f')} | "
        f"mean_ann_basis={_fmt_num(div.mean_annualized_basis, '+.2%')}"
    )
    dq_flags_str = ", ".join(dq.flags) if dq.flags else "none"
    print(
        f"Futures Roll / DQ            : adjust={cc.adjustment}, field={cc.price_field}, "
        f"rolls={len(cc.rolls)}, DQ={dq.level.value.upper()} (flags={dq_flags_str})"
    )
    if div.warnings:
        print(f"Warnings                     : {', '.join(div.warnings)}")
    return 0


def _cmd_universe(args: argparse.Namespace) -> int:
    today = date.today()
    if args.action == "check":
        errors = check_universe_integrity(today=today)
        u100 = load_universe("XU100", today=today)
        u50 = load_universe("XU050", today=today)
        u30 = load_universe("XU030", today=today)
        table = load_active_table(today=today)
        refresh_due = needs_universe_refresh(table.meta, today)
        counts = {
            "XU100": len(u100.symbols),
            "XU050": len(u50.symbols),
            "XU030": len(u30.symbols),
        }
        if args.as_json:
            payload: dict[str, object] = {
                "ok": len(errors) == 0,
                "errors": errors,
                "as_of": u100.as_of,
                "period": u100.period,
                "source_origin": u100.source_origin,
                "counts": counts,
                "stale_warning": u100.stale_warning,
                "refresh_due": refresh_due,
            }
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0 if not errors else 1
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        print(
            f"OK | XU100={counts['XU100']}, XU050={counts['XU050']}, XU030={counts['XU030']} "
            f"(XU030 <= XU050 <= XU100) | as_of={u100.as_of} ({u100.period}) | "
            f"origin={u100.source_origin} | refresh_due={refresh_due}"
        )
        if u100.stale_warning:
            print(f"WARNING: {u100.stale_warning}")
        return 0

    if args.action == "update":
        try:
            res = update_universe(force=args.force, today=today)
        except (UniverseUpdateError, OSError) as exc:
            active = load_active_table(today=today)
            active_as_of = str(active.meta.get("as_of", ""))
            active_period = str(active.meta.get("period", ""))
            if args.as_json:
                fail_payload: dict[str, object] = {
                    "status": "failed",
                    "as_of": active_as_of,
                    "period": active_period,
                    "source_origin": active.origin,
                    "diff": None,
                    "notices": [],
                    "error": str(exc),
                }
                print(json.dumps(fail_payload, indent=2, ensure_ascii=False))
                return 1
            print(
                f"ERROR: Universe update failed: {exc}. "
                f"Active list unchanged: {active.origin} as_of={active_as_of} ({active_period}).",
                file=sys.stderr,
            )
            return 1

        res_as_of = str(res.table.meta.get("as_of", ""))
        res_period = str(res.table.meta.get("period", ""))
        if args.as_json:
            upd_payload: dict[str, object] = {
                "status": res.status,
                "as_of": res_as_of,
                "period": res_period,
                "source_origin": res.table.origin,
                "diff": res.diff.to_dict() if res.diff is not None else None,
                "notices": list(res.notices),
                "error": res.error,
            }
            print(json.dumps(upd_payload, indent=2, ensure_ascii=False))
            return 1 if res.status == "failed" else 0

        if res.status == "failed":
            print(
                f"ERROR: Universe update failed: {res.error or 'unknown error'}. "
                f"Active list unchanged: {res.table.origin} as_of={res_as_of} ({res_period}).",
                file=sys.stderr,
            )
            return 1

        if res.status == "fresh":
            print(
                f"Universe is up to date ({res.table.origin} as_of={res_as_of}, {res_period}). "
                "Use --force to download anyway."
            )
            return 0

        if res.status == "updated":
            print(f"Universe updated: as_of={res_as_of} ({res_period}, origin={res.table.origin})")
        else:
            print(f"Universe {res.status}: as_of={res_as_of} ({res_period}, origin={res.table.origin})")

        if res.diff is not None:
            ordered_keys: list[str] = [
                k for k in ("XU100", "XU050", "XU030") if k in res.diff.indices
            ]
            ordered_keys.extend(k for k in res.diff.indices if k not in ordered_keys)
            for idx in ordered_keys:
                idx_diff = res.diff.indices[idx]
                tokens = [f"+{s}" for s in idx_diff.added] + [f"-{s}" for s in idx_diff.removed]
                if tokens:
                    print(f"{idx}: {', '.join(tokens)}")
                else:
                    print(f"{idx}: no changes")
            if res.diff.sector_changes:
                print("Sector changes:")
                for sym, old_sec, new_sec in res.diff.sector_changes:
                    print(f"  {sym}: {old_sec or '(none)'} -> {new_sec or '(none)'}")
            if res.diff.name_changes:
                print(f"Name changes: {', '.join(res.diff.name_changes)}")
            if res.diff.period_change is not None:
                old_p, new_p = res.diff.period_change
                print(f"Period change: {old_p} -> {new_p}")
        for notice in res.notices:
            print(f"NOTICE: {notice}")
        return 0

    uni = load_universe(args.index, sector=args.sector, today=today)
    if args.as_json:
        show_payload: dict[str, object] = {
            "name": uni.name,
            "as_of": uni.as_of,
            "period": uni.period,
            "source_origin": uni.source_origin,
            "source_url": uni.source_url,
            "count": len(uni.symbols),
            "stale_warning": uni.stale_warning,
            "constituents": [
                {
                    "symbol": c.symbol,
                    "name": c.name,
                    "main_sector": c.main_sector,
                    "sub_sector": c.sub_sector,
                    "xu030": c.xu030,
                    "xu050": c.xu050,
                    "xu100": c.xu100,
                }
                for c in uni.constituents
            ],
        }
        print(json.dumps(show_payload, indent=2, ensure_ascii=False))
        return 0

    print(
        f"Universe: {uni.name} | Count: {len(uni.symbols)} | "
        f"as_of={uni.as_of} ({uni.period}) | origin={uni.source_origin}"
    )
    if uni.stale_warning:
        print(f"WARNING: {uni.stale_warning}")
    for c in uni.constituents:
        sec = f"{c.main_sector}/{c.sub_sector}" if c.sub_sector else c.main_sector
        tags = []
        if c.xu030:
            tags.append("XU030")
        if c.xu050:
            tags.append("XU050")
        if c.xu100:
            tags.append("XU100")
        print(f"  {c.symbol:<7} {c.name:<30} {sec:<12} {','.join(tags)}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    host = args.host.strip()
    is_loopback = host in ("127.0.0.1", "localhost", "::1")
    if not is_loopback and not args.allow_remote:
        print(
            f"ERROR: Binding to non-loopback host '{host}' requires --allow-remote.",
            file=sys.stderr,
        )
        return 2
    if not is_loopback:
        print(
            f"WARNING: Serving bist-hurst-regime on '{host}:{args.port}' with --allow-remote. "
            "No authentication is enabled; use only on trusted networks.",
            file=sys.stderr,
        )

    try:
        import uvicorn

        from .scanner.store import HistoryStore
        from .web import create_app
    except ImportError as exc:
        print(
            f"ERROR: Web dependencies not installed ({exc}). "
            "Install with: pip install 'bist-hurst-regime[web]'",
            file=sys.stderr,
        )
        return 1

    store = HistoryStore(args.db) if args.db else HistoryStore()
    app = create_app(store=store, allow_remote=args.allow_remote)
    url = f"http://{host}:{args.port}"
    print(f"bist-hurst Obsidian Desk listening at {url} (Ctrl+C to stop)")

    if not args.no_browser:
        import threading
        import webbrowser

        def _open() -> None:
            import time

            time.sleep(0.8)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run(app, host=host, port=args.port, workers=1, log_level="warning")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bist-hurst",
        description="Statistically calibrated Hurst exponent regime scanner for BIST100.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # scan
    p_scan = sub.add_parser("scan", help="Scan a BIST index (default: XU100) across timeframes")
    p_scan.add_argument("--index", default="XU100", help="Index: XU100 (default), XU050, XU030")
    p_scan.add_argument("--universe-file", default=None, help="Path to custom ticker CSV/text file")
    p_scan.add_argument("--tickers", default=None, help="Comma-separated ticker override (e.g. THYAO,GARAN)")
    p_scan.add_argument("--sector", default=None, help="Official BIST sector filter (e.g. XBANK, XUSIN)")
    p_scan.add_argument("--tf", default="D,W", help="Comma-separated timeframes (default: D,W)")
    p_scan.add_argument("--window", type=int, default=None, help="Override return window size N")
    p_scan.add_argument("--null", choices=["wild", "gaussian"], default="wild", help="Null test mode")
    p_scan.add_argument("--n-boot", type=int, default=299, help="Wild bootstrap resamples (default: 299)")
    p_scan.add_argument("--experimental", action="store_true", help="Allow experimental 1H timeframe")
    p_scan.add_argument("--no-cache", action="store_true", help="Disable on-disk OHLCV cache")
    p_scan.add_argument("--no-save", action="store_true", help="Do not persist scan to SQLite history")
    p_scan.add_argument(
        "--no-universe-update",
        action="store_true",
        help="Disable automatic BIST universe refresh before scanning",
    )
    p_scan.add_argument(
        "--allow-stale",
        action="store_true",
        help="Use out-of-date cached bars when market data cannot be refreshed",
    )
    p_scan.add_argument("--format", choices=["table", "json", "csv"], default="table")
    p_scan.add_argument("--out", default=None, help="Optional output file path (.csv or .json)")
    p_scan.set_defaults(func=_cmd_scan)

    # ticker
    p_tk = sub.add_parser("ticker", help="Multi-timeframe profile and rolling history for a single ticker")
    p_tk.add_argument("symbol", help="BIST ticker symbol (e.g. THYAO or THYAO.IS)")
    p_tk.add_argument("--tf", default="D,W,M", help="Timeframes (default: D,W,M)")
    p_tk.add_argument("--window", type=int, default=None, help="Override window size N")
    p_tk.add_argument("--null", choices=["wild", "gaussian"], default="wild")
    p_tk.add_argument("--n-boot", type=int, default=299)
    p_tk.add_argument("--experimental", action="store_true", help="Allow experimental 1H timeframe")
    p_tk.add_argument("--no-cache", action="store_true")
    p_tk.add_argument(
        "--allow-stale",
        action="store_true",
        help="Use out-of-date cached bars when market data cannot be refreshed",
    )
    p_tk.add_argument("--history", action="store_true", help="Print recent rolling H* history")
    p_tk.add_argument("--history-bars", type=int, default=15, help="Number of trailing history bars")
    p_tk.add_argument("--format", choices=["table", "json"], default="table")
    p_tk.set_defaults(func=_cmd_ticker)

    # estimate
    p_est = sub.add_parser("estimate", help="Estimate Hurst exponent from a local CSV file")
    p_est.add_argument("--csv", required=True, help="Path to CSV file")
    p_est.add_argument("--column", default="Close", help="Price or return column name (default: Close)")
    p_est.add_argument("--is-returns", action="store_true", help="Treat column as log-returns")
    p_est.add_argument("--window", type=int, default=None, help="Use only trailing N returns")
    p_est.add_argument("--null", choices=["wild", "gaussian"], default="wild")
    p_est.add_argument("--n-boot", type=int, default=299)
    p_est.add_argument("--force", action="store_true", help="Allow N < 128 with low_precision flag")
    p_est.add_argument(
        "--diagnostics",
        action="store_true",
        help="Include Lo modified R/S, GPH, and Local Whittle long-memory diagnostics",
    )
    p_est.add_argument("--format", choices=["table", "json"], default="table")
    p_est.set_defaults(func=_cmd_estimate)

    # validate
    p_val = sub.add_parser("validate", help="Run synthetic Monte Carlo validation benchmark suite")
    p_val.add_argument(
        "--suite",
        choices=["core", "memory"],
        default="core",
        help="Validation suite: core (default, 8 scenarios) or memory (Lo R/S + GPH + LW)",
    )
    p_val.add_argument("--n", type=int, default=250, help="Sample size N (default: 250)")
    p_val.add_argument("--m", type=int, default=500, help="Monte Carlo paths M (default: 500)")
    p_val.add_argument("--quick", action="store_true", help="Fast CI mode (M=200)")
    p_val.set_defaults(func=_cmd_validate)

    # viop
    p_viop = sub.add_parser(
        "viop", help="VİOP single-stock futures continuous-contract roll and spot-futures divergence"
    )
    viop_sub = p_viop.add_subparsers(dest="viop_command", required=True)

    p_vroll = viop_sub.add_parser(
        "roll", help="Build a back-adjusted continuous contract from VİOP contract CSVs"
    )
    p_vroll.add_argument(
        "--contracts", required=True, help="Path to multi-contract CSV file or directory of CSVs"
    )
    p_vroll.add_argument("--underlying", default=None, help="Optional underlying filter (e.g. THYAO)")
    p_vroll.add_argument(
        "--rule",
        choices=["days_before_expiry", "volume_oi_crossover"],
        default="days_before_expiry",
        help="Roll trigger rule (default: days_before_expiry)",
    )
    p_vroll.add_argument(
        "--roll-days",
        type=int,
        default=2,
        help="Trading days before expiry to roll (also crossover deadline, default: 2)",
    )
    p_vroll.add_argument(
        "--crossover-metric",
        choices=["volume", "open_interest", "either"],
        default="either",
        help="Liquidity metric for volume_oi_crossover rule (default: either)",
    )
    p_vroll.add_argument(
        "--adjust",
        choices=["ratio", "difference", "none"],
        default="ratio",
        help="Back-adjustment method (default: ratio)",
    )
    p_vroll.add_argument(
        "--price-field",
        choices=["Settlement", "Close"],
        default="Settlement",
        help="Contract price column to roll (default: Settlement)",
    )
    p_vroll.add_argument("--out", default=None, help="Optional output CSV path for continuous series")
    p_vroll.add_argument("--format", choices=["table", "json"], default="table")
    p_vroll.set_defaults(func=_cmd_viop_roll)

    p_vdiv = viop_sub.add_parser(
        "divergence",
        help="Estimate spot-vs-futures Hurst divergence with paired circular block bootstrap",
    )
    p_vdiv.add_argument("--spot", required=True, help="Path to spot CSV (with Date and price columns)")
    p_vdiv.add_argument(
        "--futures", required=True, help="Path to VİOP contracts CSV file or directory of CSVs"
    )
    p_vdiv.add_argument(
        "--spot-column", default="Close", help="Spot price column for log-returns (default: Close)"
    )
    p_vdiv.add_argument(
        "--spot-raw-column",
        default=None,
        help="Optional unadjusted spot price column for raw basis computation",
    )
    p_vdiv.add_argument("--underlying", default=None, help="Optional underlying filter (e.g. THYAO)")
    p_vdiv.add_argument(
        "--rule",
        choices=["days_before_expiry", "volume_oi_crossover"],
        default="days_before_expiry",
        help="Roll trigger rule (default: days_before_expiry)",
    )
    p_vdiv.add_argument(
        "--roll-days",
        type=int,
        default=2,
        help="Trading days before expiry to roll (also crossover deadline, default: 2)",
    )
    p_vdiv.add_argument(
        "--crossover-metric",
        choices=["volume", "open_interest", "either"],
        default="either",
        help="Liquidity metric for volume_oi_crossover rule (default: either)",
    )
    p_vdiv.add_argument(
        "--adjust",
        choices=["ratio", "difference", "none"],
        default="ratio",
        help="Back-adjustment method (default: ratio)",
    )
    p_vdiv.add_argument(
        "--price-field",
        choices=["Settlement", "Close"],
        default="Settlement",
        help="Contract price column to roll (default: Settlement)",
    )
    p_vdiv.add_argument("--window", type=int, default=None, help="Use only trailing N aligned returns")
    p_vdiv.add_argument(
        "--n-boot",
        type=int,
        default=999,
        help="Paired circular block bootstrap resamples (default: 999)",
    )
    p_vdiv.add_argument(
        "--block-length",
        type=int,
        default=None,
        help="Bootstrap block length L (default: ceil(sqrt(N)))",
    )
    p_vdiv.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    p_vdiv.add_argument("--format", choices=["table", "json"], default="table")
    p_vdiv.set_defaults(func=_cmd_viop_divergence)

    # universe
    p_uni = sub.add_parser(
        "universe", help="Inspect, verify, or update official BIST index constituents"
    )
    p_uni.add_argument("action", choices=["show", "check", "update"], help="Action to run")
    p_uni.add_argument("--index", default="XU100", help="Index for show (XU100, XU050, XU030)")
    p_uni.add_argument("--sector", default=None, help="Optional official sector code")
    p_uni.add_argument(
        "--force", action="store_true", help="Force download during update even if fresh"
    )
    p_uni.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    p_uni.set_defaults(func=_cmd_universe)

    # serve
    p_srv = sub.add_parser("serve", help="Launch local Obsidian Desk web dashboard")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    p_srv.add_argument("--db", default=None, help="Optional custom SQLite history DB path")
    p_srv.add_argument("--no-browser", action="store_true", help="Do not auto-open web browser")
    p_srv.add_argument(
        "--allow-remote",
        action="store_true",
        help="Allow binding to non-loopback hosts (disables TrustedHost local restriction)",
    )
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
