#!/usr/bin/env python3
"""Generate a candidate catalog over extracted Table 1 event windows."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from detection.cli.evaluate_detection_pipeline import apply_overrides
from detection.core.pipeline import (
    LoadedSample,
    detect_events_in_block,
    load_config,
    read_sample_array,
    resolve_sample_path,
    sanitize_config,
    write_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a permissive candidate catalog for label curation.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--p-threshold", type=float, default=None)
    parser.add_argument("--s-threshold", type=float, default=None)
    parser.add_argument("--semblance-win", type=float, default=None)
    parser.add_argument("--semblance-order", type=int, default=None)
    parser.add_argument("--weight-flag", default=None)
    parser.add_argument("--min-interpick-distance", type=float, default=None)
    parser.add_argument("--min-channels-with-support", type=int, default=None)
    parser.add_argument("--bandpass-low-hz", type=float, default=None)
    parser.add_argument("--bandpass-high-hz", type=float, default=None)
    return parser.parse_args()


def read_manifest_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def load_event_samples(manifest_path: Path) -> tuple[list[LoadedSample], dict[str, dict[str, str]]]:
    rows = read_manifest_rows(manifest_path)
    samples: list[LoadedSample] = []
    metadata_by_sample_id: dict[str, dict[str, str]] = {}
    for row in rows:
        sample_id = row["sample_id"]
        sample_path = resolve_sample_path(row["sample_path"], manifest_path)
        sample = LoadedSample(
            sample_id=sample_id,
            sample_path=sample_path,
            block=read_sample_array(sample_path),
            dt=float(row["dt"]),
            source_time_epoch=float(row["source_time_epoch"]),
            date=row.get("date", ""),
            source_filename=row.get("source_filename", ""),
        )
        samples.append(sample)
        metadata_by_sample_id[sample_id] = row
    return samples, metadata_by_sample_id


def main() -> int:
    args = parse_args()
    config = sanitize_config(apply_overrides(load_config(args.config), args))
    samples, sample_metadata = load_event_samples(args.manifest)

    rows: list[dict[str, Any]] = []
    for sample in samples:
        result = detect_events_in_block(sample, config)
        sample_row = sample_metadata[sample.sample_id]
        for event in result["events"]:
            candidate_id = f"{sample.sample_id}_cand_{int(event['event_index']):03d}"
            row = dict(event)
            row.update(
                {
                    "candidate_id": candidate_id,
                    "event_id": sample_row.get("event_id", sample.sample_id),
                    "wave_type": sample_row.get("wave_type", ""),
                    "table1_minute_utc": sample_row.get("table1_minute_utc", ""),
                    "search_start_epoch": sample_row.get("search_start_epoch", ""),
                    "search_end_epoch": sample_row.get("search_end_epoch", ""),
                    "candidate_time_s": event["event_time_s"],
                    "candidate_time_epoch": event["event_time_epoch"],
                }
            )
            rows.append(row)

    write_csv(args.output_csv, rows)
    print({"num_candidates": len(rows), "output_csv": str(args.output_csv)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
