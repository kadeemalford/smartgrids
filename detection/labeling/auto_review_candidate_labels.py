#!/usr/bin/env python3
"""Automatically assign review labels to Table 1 event candidates.

This script replaces the manual review step with weak labels derived from the
candidate signal features. It keeps one high-quality candidate per Table 1 event
as positive, marks low-quality/noisy candidates as negative, and leaves the
uncertain middle region ignored.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from detection.core.pipeline import write_csv


QUALITY_FEATURES: tuple[tuple[str, float, str, bool], ...] = (
    ("score", 1.50, "high", True),
    ("semblance", 1.20, "high", False),
    ("support_fraction", 1.00, "high", False),
    ("peak_to_background", 0.80, "high", True),
    ("peak_to_second_peak", 0.50, "high", True),
    ("mean_neighbor_corr", 0.60, "high", False),
    ("moveout_r2", 0.80, "high", False),
    ("pick_dispersion_s", 0.50, "low", False),
    ("max_channel_energy_fraction", 0.80, "low", False),
    ("top_quartile_energy_fraction", 0.40, "low", False),
    ("band_6_8_to_1_12_ratio", 0.50, "low", False),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-review candidate labels from signal features.")
    parser.add_argument("--candidate-csv", type=Path, required=True)
    parser.add_argument("--output-review-csv", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument(
        "--min-positive-quality",
        type=float,
        default=0.55,
        help="Minimum composite quality for automatic positives. Default: 0.55.",
    )
    parser.add_argument(
        "--negative-quality-max",
        type=float,
        default=0.45,
        help="Maximum composite quality for automatic easy negatives. Default: 0.45.",
    )
    parser.add_argument(
        "--ambiguous-margin",
        type=float,
        default=0.03,
        help="If the best and second-best candidates are closer than this, annotate the positive as low margin. Default: 0.03.",
    )
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def as_float(row: dict[str, Any], key: str) -> float:
    value = row.get(key)
    if value in {None, ""}:
        return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def transform_value(value: float, log_scale: bool) -> float:
    if not math.isfinite(value):
        return 0.0
    if log_scale:
        return math.log1p(max(value, 0.0))
    return value


def percentile_scores(values: list[float]) -> list[float]:
    if not values:
        return []
    order = sorted(range(len(values)), key=lambda index: values[index])
    scores = [0.0] * len(values)
    if len(values) == 1:
        scores[order[0]] = 1.0
        return scores
    for rank, index in enumerate(order):
        scores[index] = rank / float(len(values) - 1)
    return scores


def attach_quality(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = [dict(row) for row in rows]
    weighted_total = sum(weight for _, weight, _, _ in QUALITY_FEATURES)
    quality_parts = np.zeros(len(enriched), dtype=np.float64)

    for column, weight, direction, log_scale in QUALITY_FEATURES:
        values = [transform_value(as_float(row, column), log_scale) for row in enriched]
        ranks = percentile_scores(values)
        if direction == "low":
            ranks = [1.0 - rank for rank in ranks]
        for index, rank in enumerate(ranks):
            quality_parts[index] += weight * rank

    for index, row in enumerate(enriched):
        quality = float(quality_parts[index] / max(weighted_total, 1e-12))
        row["auto_quality_score"] = quality
    return enriched


def passes_positive_gate(row: dict[str, Any], min_quality: float) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    quality = float(row["auto_quality_score"])
    if quality < min_quality:
        reasons.append(f"quality<{min_quality:.2f}")
    if as_float(row, "score") < 0.08:
        reasons.append("score<0.08")
    if as_float(row, "semblance") < 0.35:
        reasons.append("semblance<0.35")
    if as_float(row, "support_fraction") < 0.40:
        reasons.append("support_fraction<0.40")
    if as_float(row, "max_channel_energy_fraction") > 0.95:
        reasons.append("single_channel_dominated")
    return not reasons, reasons


def is_easy_negative(row: dict[str, Any], negative_quality_max: float) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if float(row["auto_quality_score"]) <= negative_quality_max:
        reasons.append(f"quality<={negative_quality_max:.2f}")
    if as_float(row, "score") < 0.06:
        reasons.append("score<0.06")
    if as_float(row, "semblance") < 0.30:
        reasons.append("semblance<0.30")
    if as_float(row, "support_fraction") < 0.35:
        reasons.append("support_fraction<0.35")
    if as_float(row, "max_channel_energy_fraction") >= 0.95:
        reasons.append("single_channel_dominated")
    if as_float(row, "pick_dispersion_s") > 0.07:
        reasons.append("pick_dispersion>0.07")
    return bool(reasons), reasons


def group_by_event(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("event_id", "")), []).append(row)
    return grouped


def main() -> int:
    args = parse_args()
    rows = attach_quality(read_csv_rows(args.candidate_csv))
    grouped = group_by_event(rows)

    positive_ids: set[str] = set()
    positive_notes: dict[str, str] = {}
    skipped_positive_events: list[str] = []
    for event_id, event_rows in grouped.items():
        sorted_rows = sorted(event_rows, key=lambda row: float(row["auto_quality_score"]), reverse=True)
        best = sorted_rows[0]
        second_quality = float(sorted_rows[1]["auto_quality_score"]) if len(sorted_rows) > 1 else 0.0
        margin = float(best["auto_quality_score"]) - second_quality
        passes, gate_reasons = passes_positive_gate(best, args.min_positive_quality)
        if not passes:
            skipped_positive_events.append(event_id)
            continue

        candidate_id = str(best["candidate_id"])
        positive_ids.add(candidate_id)
        note_parts = [
            "auto_positive_best_quality_per_table1_event",
            f"quality={float(best['auto_quality_score']):.3f}",
            f"margin={margin:.3f}",
        ]
        if margin < args.ambiguous_margin:
            note_parts.append("low_margin_kept_as_best_table1_candidate")
        positive_notes[candidate_id] = "; ".join(note_parts)

    review_rows: list[dict[str, Any]] = []
    counts = {"positive": 0, "negative": 0, "ignored": 0}
    for row in rows:
        candidate_id = str(row["candidate_id"])
        if candidate_id in positive_ids:
            review_label = "positive"
            notes = positive_notes[candidate_id]
        else:
            negative, negative_reasons = is_easy_negative(row, args.negative_quality_max)
            if negative:
                review_label = "negative"
                notes = "auto_negative_easy_signal_rejection; " + "; ".join(negative_reasons)
            else:
                review_label = "ignored"
                notes = f"auto_ignored_ambiguous; quality={float(row['auto_quality_score']):.3f}"

        counts[review_label] += 1
        review_rows.append(
            {
                "candidate_id": candidate_id,
                "event_id": row.get("event_id", ""),
                "candidate_time_epoch": row.get("candidate_time_epoch", ""),
                "score": row.get("score", ""),
                "semblance": row.get("semblance", ""),
                "support_fraction": row.get("support_fraction", ""),
                "support_time_span_s": row.get("support_time_span_s", ""),
                "band_6_8_to_1_12_ratio": row.get("band_6_8_to_1_12_ratio", ""),
                "rule_0p5s_rejected": row.get("rule_0p5s_rejected", ""),
                "provisional_label": row.get("provisional_label", ""),
                "auto_quality_score": f"{float(row['auto_quality_score']):.6f}",
                "review_label": review_label,
                "review_source": f"auto_{review_label}",
                "review_notes": notes,
            }
        )

    write_csv(args.output_review_csv, review_rows)
    summary = {
        "candidate_csv": str(args.candidate_csv),
        "output_review_csv": str(args.output_review_csv),
        "num_candidates": len(rows),
        "num_events": len(grouped),
        "counts": counts,
        "events_without_auto_positive": skipped_positive_events,
        "parameters": {
            "min_positive_quality": args.min_positive_quality,
            "negative_quality_max": args.negative_quality_max,
            "ambiguous_margin": args.ambiguous_margin,
            "quality_features": [column for column, _, _, _ in QUALITY_FEATURES],
        },
    }
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
