#!/usr/bin/env python3
"""Version Table 1 events into reproducible search windows."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from detection.core.pipeline import write_csv
from detection.labeling.table1_events import build_table1_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build searchable event windows from Table 1.")
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument(
        "--search-window-s",
        type=int,
        default=120,
        help="Total search window size in seconds centered on each Table 1 minute. Default: 120",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.search_window_s <= 0:
        raise ValueError("--search-window-s must be positive.")
    rows = build_table1_rows(args.search_window_s)
    write_csv(args.output_csv, rows)
    print({"num_events": len(rows), "output_csv": str(args.output_csv)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
