#!/usr/bin/env python3
"""Search over lightweight DAS detection hyperparameters."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import time
from pathlib import Path
from typing import Any
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from detection.core.pipeline import (
    DetectionConfig,
    evaluate_loaded_samples,
    load_reference_events,
    load_samples,
    sanitize_config,
)


DEFAULT_SEARCH_SPACE = {
    "p_threshold": {"type": "float", "low": 2.0, "high": 5.0},
    "s_threshold": {"type": "float", "low": 0.5, "high": 2.5},
    "semblance_win": {"type": "float", "low": 0.03, "high": 0.20},
    "semblance_order": {"type": "int", "low": 1, "high": 4},
    "weight_flag": {"type": "categorical", "choices": [True, False]},
    "min_interpick_distance": {"type": "float", "low": 0.05, "high": 0.50},
    "min_channels_with_support": {"type": "int", "low": 8, "high": 64},
    "bandpass_low_hz": {"type": "float", "low": 0.5, "high": 4.0},
    "bandpass_high_hz": {"type": "float", "low": 6.0, "high": 20.0},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimize lightweight DAS event detection hyperparameters."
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
        help="Optional sample manifest with dt and metadata.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where optimization results will be stored.",
    )
    parser.add_argument(
        "--reference-csv",
        type=Path,
        default=None,
        help="Optional CSV with reference event times for supervised optimization.",
    )
    parser.add_argument(
        "--search-space-json",
        type=Path,
        default=None,
        help="Optional JSON file defining the search space.",
    )
    parser.add_argument(
        "--search-type",
        choices=["random", "grid"],
        default="random",
        help="Search strategy. Default: random",
    )
    parser.add_argument(
        "--num-trials",
        type=int,
        default=32,
        help="Number of random trials to evaluate. Default: 32",
    )
    parser.add_argument(
        "--grid-steps",
        type=int,
        default=3,
        help="Number of evenly spaced values per numeric parameter in grid search. Default: 3",
    )
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=None,
        help="Optional limit on how many samples to preload for optimization.",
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
        help="Matching tolerance in seconds for supervised optimization. Default: 0.25",
    )
    parser.add_argument("--seed", type=int, default=2024, help="Random seed. Default: 2024")
    return parser.parse_args()


def load_search_space(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return DEFAULT_SEARCH_SPACE
    payload = json.loads(path.read_text())
    return payload.get("space", payload)


def sample_from_spec(spec: dict[str, Any], rng: random.Random) -> Any:
    spec_type = spec["type"]
    if spec_type == "float":
        return rng.uniform(float(spec["low"]), float(spec["high"]))
    if spec_type == "int":
        return rng.randint(int(spec["low"]), int(spec["high"]))
    if spec_type == "categorical":
        return rng.choice(list(spec["choices"]))
    raise ValueError(f"Unsupported search space type: {spec_type}")


def grid_values_from_spec(spec: dict[str, Any], steps: int) -> list[Any]:
    spec_type = spec["type"]
    if spec_type == "categorical":
        return list(spec["choices"])
    if steps <= 1:
        if spec_type == "float":
            return [float(spec["low"])]
        return [int(spec["low"])]
    if spec_type == "float":
        low = float(spec["low"])
        high = float(spec["high"])
        return [low + (high - low) * index / (steps - 1) for index in range(steps)]
    if spec_type == "int":
        low = int(spec["low"])
        high = int(spec["high"])
        values = {int(round(low + (high - low) * index / (steps - 1))) for index in range(steps)}
        return sorted(values)
    raise ValueError(f"Unsupported search space type: {spec_type}")


def dict_to_config(values: dict[str, Any]) -> DetectionConfig:
    return sanitize_config(
        DetectionConfig(
            p_threshold=float(values["p_threshold"]),
            s_threshold=float(values["s_threshold"]),
            semblance_win=float(values["semblance_win"]),
            semblance_order=int(values["semblance_order"]),
            weight_flag=bool(values["weight_flag"]),
            min_interpick_distance=float(values["min_interpick_distance"]),
            min_channels_with_support=int(values["min_channels_with_support"]),
            bandpass_low_hz=float(values["bandpass_low_hz"]),
            bandpass_high_hz=float(values["bandpass_high_hz"]),
        )
    )


def write_trials_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    search_space = load_search_space(args.search_space_json)
    samples = load_samples(
        samples_dir=args.samples_dir,
        manifest_path=args.manifest,
        sample_limit=args.sample_limit,
        default_dt=args.dt,
    )
    reference_events = load_reference_events(args.reference_csv)

    if args.search_type == "random":
        trials_values = [
            {name: sample_from_spec(spec, rng) for name, spec in search_space.items()}
            for _ in range(args.num_trials)
        ]
    else:
        names = list(search_space.keys())
        values_by_name = [grid_values_from_spec(search_space[name], args.grid_steps) for name in names]
        trials_values = [dict(zip(names, combination)) for combination in itertools.product(*values_by_name)]

    trial_rows: list[dict[str, Any]] = []
    best_result = None
    best_config = None
    best_summary = None
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    for trial_index, values in enumerate(trials_values):
        config = dict_to_config(values)
        results = evaluate_loaded_samples(
            samples=samples,
            config=config,
            reference_events=reference_events,
            match_tolerance_s=args.match_tolerance_s,
        )
        summary = results["summary"]
        row = {
            "trial_index": trial_index,
            "objective": summary["objective"],
            "total_events": summary["total_events"],
            "events_per_hour": summary["events_per_hour"],
            "mean_event_semblance": summary["mean_event_semblance"],
            "mean_event_support_fraction": summary["mean_event_support_fraction"],
            "mean_pick_dispersion_s": summary["mean_pick_dispersion_s"],
            **config.to_json_dict(),
        }
        if results["reference_metrics"]:
            row.update(
                {
                    "precision": results["reference_metrics"]["precision"],
                    "recall": results["reference_metrics"]["recall"],
                    "f1": results["reference_metrics"]["f1"],
                    "mean_time_error_s": results["reference_metrics"]["mean_time_error_s"],
                    "fp": results["reference_metrics"]["fp"],
                    "fn": results["reference_metrics"]["fn"],
                }
            )
        trial_rows.append(row)

        if best_result is None or float(summary["objective"]) > float(best_result["summary"]["objective"]):
            best_result = results
            best_config = config
            best_summary = summary

        print(
            f"trial={trial_index:03d} objective={summary['objective']:.4f} "
            f"events={summary['total_events']} eph={summary['events_per_hour']:.2f}",
            flush=True,
        )

    if best_result is None or best_config is None or best_summary is None:
        raise RuntimeError("No trials were evaluated.")

    write_trials_csv(args.output_dir / "trials.csv", trial_rows)
    (args.output_dir / "best_config.json").write_text(
        json.dumps(best_config.to_json_dict(), indent=2, sort_keys=True)
    )

    summary_payload = {
        "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "search_type": args.search_type,
        "num_trials": len(trials_values),
        "dataset": {
            "samples_dir": str(args.samples_dir),
            "manifest": str(args.manifest) if args.manifest else None,
            "sample_limit": args.sample_limit,
            "reference_csv": str(args.reference_csv) if args.reference_csv else None,
        },
        "best_summary": best_summary,
        "best_config": best_config.to_json_dict(),
        "top_trials": sorted(trial_rows, key=lambda row: float(row["objective"]), reverse=True)[:5],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2, sort_keys=True))
    print(json.dumps(summary_payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
