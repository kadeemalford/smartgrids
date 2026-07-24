#!/usr/bin/env python3
"""Extract lightweight event-candidate features for false-positive filtering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from detection.core.pipeline import (
    evaluate_loaded_samples,
    label_events_from_references,
    load_config,
    load_reference_events,
    load_samples,
    sanitize_config,
    write_csv,
)
from detection.cli.evaluate_detection_pipeline import apply_overrides


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract tabular event-candidate features from the lightweight DAS detection pipeline."
    )
    parser.add_argument("--samples-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--reference-csv", type=Path, default=None)
    parser.add_argument("--sample-limit", type=int, default=None)
    parser.add_argument("--dt", type=float, default=None)
    parser.add_argument("--match-tolerance-s", type=float, default=0.25)
    parser.add_argument(
        "--label-unmatched-as-negative",
        action="store_true",
        help="If set, unmatched detections are labeled as negatives instead of left unlabeled.",
    )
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


def main() -> int:
    args = parse_args()
    config = apply_overrides(load_config(args.config), args)
    config = sanitize_config(config)
    samples = load_samples(
        samples_dir=args.samples_dir,
        manifest_path=args.manifest,
        sample_limit=args.sample_limit,
        default_dt=args.dt,
    )
    references = load_reference_events(args.reference_csv)
    results = evaluate_loaded_samples(
        samples=samples,
        config=config,
        reference_events=references,
        match_tolerance_s=args.match_tolerance_s,
    )

    events = results["events"]
    label_stats: dict[str, int] | dict[str, float] = {}
    if references:
        samples_by_id = {sample.sample_id: sample for sample in samples}
        events, label_stats = label_events_from_references(
            detected_events=events,
            reference_events=references,
            samples_by_id=samples_by_id,
            tolerance_s=args.match_tolerance_s,
            unmatched_label=0 if args.label_unmatched_as_negative else None,
        )

    write_csv(args.output_csv, events)
    if args.summary_json is not None:
        summary_payload = {
            "dataset": {
                "samples_dir": str(args.samples_dir),
                "manifest": str(args.manifest) if args.manifest else None,
                "reference_csv": str(args.reference_csv) if args.reference_csv else None,
                "sample_limit": args.sample_limit,
            },
            "detection_summary": results["summary"],
            "reference_metrics": results["reference_metrics"],
            "label_stats": label_stats,
            "output_csv": str(args.output_csv),
        }
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary_payload, indent=2, sort_keys=True))

    print(
        json.dumps(
            {
                "num_events": len(events),
                "output_csv": str(args.output_csv),
                "label_stats": label_stats,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
