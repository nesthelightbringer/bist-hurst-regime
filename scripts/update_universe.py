"""Refresh packaged official BIST index constituents from Borsa Istanbul.

Usage:
    python scripts/update_universe.py [--force] [--summary PATH]
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from bist_hurst_regime.universe.loader import SUPPORTED_INDICES
from bist_hurst_regime.universe.updater import UniverseUpdateError, update_packaged

DEFAULT_DATA_DIR = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "bist_hurst_regime"
    / "universe"
    / "data"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Update packaged official BIST index constituents from Borsa Istanbul.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Write packaged files even when only as_of changed.",
    )
    parser.add_argument(
        "--summary",
        default=None,
        metavar="PATH",
        help="Write a Markdown diff summary to PATH.",
    )
    return parser


def main(argv: Sequence[str] | None = None, *, data_dir: Path | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    target_dir = data_dir or DEFAULT_DATA_DIR

    try:
        result = update_packaged(target_dir, force=args.force)
    except (UniverseUpdateError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if result.diff is not None:
        for idx in SUPPORTED_INDICES:
            idx_diff = result.diff.indices.get(idx)
            if idx_diff is not None and (idx_diff.added or idx_diff.removed):
                added = ", ".join(idx_diff.added) if idx_diff.added else "-"
                removed = ", ".join(idx_diff.removed) if idx_diff.removed else "-"
                print(f"{idx}: +{added} | -{removed}")
        for sym, old_s, new_s in result.diff.sector_changes:
            print(f"SECTOR {sym}: {old_s or 'NONE'} -> {new_s or 'NONE'}")
        if result.diff.period_change is not None:
            old_p, new_p = result.diff.period_change
            print(f"PERIOD: {old_p} -> {new_p}")

    for notice in result.notices:
        print(f"NOTICE: {notice}")

    if args.summary:
        summary_path = Path(args.summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        body = (
            result.diff.to_markdown()
            if result.diff is not None
            else "## BIST Index Constituents Update\n\nInitial table written.\n"
        )
        if result.notices:
            body += "\n### Notices\n\n" + "\n".join(f"- {n}" for n in result.notices) + "\n"
        summary_path.write_bytes(body.encode("utf-8"))

    as_of = result.table.meta.get("as_of", "")
    period = result.table.meta.get("period", "")
    if result.status == "updated":
        print(f"Updated packaged BIST universe ({as_of} / {period}): {target_dir}")
    else:
        print(f"No packaged BIST universe changes ({as_of} / {period}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
