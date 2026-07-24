#!/usr/bin/env python3
"""Evaluate the lightweight DAS detection pipeline on processed samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from detection.core.pipeline import (
    DetectionConfig,
    evaluate_loaded_samples,
    load_config,
    load_reference_events,
    load_samples,
    parse_bool,
    sanitize_config,
    write_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a lightweight DAS event detection pipeline on processed samples."
    )
    parser.add_argument(
        "--samples-dir",
        type=Path,
        required=True,
        help="Directory containing processed DAS samples (.npy or .npz).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional sample manifest with dt and metadata. Recommended for training_data manifests.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where summary, detections, and per-sample metrics will be saved.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional JSON config file for detection parameters.",
    )
    parser.add_argument(
        "--reference-csv",
        type=Path,
        default=None,
        help="Optional CSV with reference event times for supervised evaluation.",
    )
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=None,
        help="Optional limit on how many samples to evaluate.",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=None,
        help="Fallback dt in seconds when no manifest metadata is available.",
    )
    parser.add_argument(
        "--match-tolerance-s",
        type=float,
        default=0.25,
        help="Matching tolerance in seconds for supervised event alignment. Default: 0.25",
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


def apply_overrides(base: DetectionConfig, args: argparse.Namespace) -> DetectionConfig:
    config = DetectionConfig(**base.to_json_dict())
    overrides = {
        "p_threshold": args.p_threshold,
        "s_threshold": args.s_threshold,
        "semblance_win": args.semblance_win,
        "semblance_order": args.semblance_order,
        "min_interpick_distance": args.min_interpick_distance,
        "min_channels_with_support": args.min_channels_with_support,
        "bandpass_low_hz": args.bandpass_low_hz,
        "bandpass_high_hz": args.bandpass_high_hz,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(config, key, value)
    if args.weight_flag is not None:
        config.weight_flag = parse_bool(args.weight_flag)
    return sanitize_config(config)


def main() -> int:
    args = parse_args()
    config = apply_overrides(load_config(args.config), args)
    samples = load_samples(
        samples_dir=args.samples_dir,
        manifest_path=args.manifest,
        sample_limit=args.sample_limit,
        default_dt=args.dt,
    )
    reference_events = load_reference_events(args.reference_csv)
    results = evaluate_loaded_samples(
        samples=samples,
        config=config,
        reference_events=reference_events,
        match_tolerance_s=args.match_tolerance_s,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "detections.csv", results["events"])
    write_csv(args.output_dir / "per_sample_metrics.csv", results["sample_metrics"])
    if results["reference_metrics"]:
        write_csv(
            args.output_dir / "matched_reference_events.csv",
            results["reference_metrics"].get("matched_pairs", []),
        )

    summary = dict(results["summary"])
    if results["reference_metrics"]:
        summary["reference_metrics"] = {
            key: value
            for key, value in results["reference_metrics"].items()
            if key != "matched_pairs"
        }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
