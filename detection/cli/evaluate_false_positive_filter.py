#!/usr/bin/env python3
"""Evaluate a trained false-positive filter on a labeled feature CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import sys
from typing import Any

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from detection.core.false_positive_filter import (  # noqa: E402
    build_feature_matrix,
    compute_binary_metrics,
    heuristic_accept,
    labels_from_rows,
    parse_label,
    predict_scores,
    read_csv_rows,
    write_json,
)
from detection.core.pipeline import write_csv  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained false-positive filter on labeled features.")
    parser.add_argument("--features-csv", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subset-csv", type=Path, default=None, help="Optional CSV whose candidate_id values define the evaluation subset.")
    parser.add_argument("--decision-threshold", type=float, default=None)
    return parser.parse_args()


def rows_with_labels(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [row for row in rows if parse_label(row.get("label")) is not None]


def subset_ids(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    return {row["candidate_id"] for row in read_csv_rows(path) if row.get("candidate_id")}


def attach_predictions(rows: list[dict[str, Any]], scores: np.ndarray, predictions: np.ndarray) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row, score, prediction in zip(rows, scores, predictions, strict=False):
        item = dict(row)
        item["filter_score"] = float(score)
        item["filter_accept"] = int(prediction)
        output.append(item)
    return output


def compute_fp_per_hour(rows: list[dict[str, Any]], predictions: np.ndarray) -> float:
    duration_hours = sum(float(row.get("sample_duration_s", 0.0) or 0.0) for row in rows) / 3600.0
    duration_hours = max(duration_hours, 1e-8)
    labels = labels_from_rows(rows)
    false_positives = int(np.sum((labels == 0) & (predictions == 1)))
    return false_positives / duration_hours


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = rows_with_labels(read_csv_rows(args.features_csv))
    ids = subset_ids(args.subset_csv)
    if ids is not None:
        rows = [row for row in rows if row.get("candidate_id") in ids]
    if not rows:
        raise ValueError("No labeled rows available for evaluation.")

    with args.model.open("rb") as fp:
        payload = pickle.load(fp)
    model = payload["model"]
    feature_columns = list(payload["feature_columns"])
    threshold = float(args.decision_threshold) if args.decision_threshold is not None else float(payload["decision_threshold"])

    features = build_feature_matrix(rows, feature_columns)
    labels = labels_from_rows(rows)
    scores = predict_scores(model, features)
    predictions = (scores >= threshold).astype(np.int64)
    raw_predictions = np.ones_like(labels)
    heuristic_predictions = np.asarray([int(heuristic_accept(row)) for row in rows], dtype=np.int64)

    summary = {
        "features_csv": str(args.features_csv),
        "model": str(args.model),
        "subset_csv": str(args.subset_csv) if args.subset_csv is not None else None,
        "decision_threshold": threshold,
        "num_rows": len(rows),
        "positive_rows": int(np.sum(labels == 1)),
        "negative_rows": int(np.sum(labels == 0)),
        "raw_candidates": {
            **compute_binary_metrics(labels, raw_predictions),
            "false_positives_per_hour": compute_fp_per_hour(rows, raw_predictions),
        },
        "heuristic_filter": {
            **compute_binary_metrics(labels, heuristic_predictions),
            "false_positives_per_hour": compute_fp_per_hour(rows, heuristic_predictions),
        },
        "classifier": {
            **compute_binary_metrics(labels, predictions),
            "false_positives_per_hour": compute_fp_per_hour(rows, predictions),
        },
    }
    write_csv(args.output_dir / "predictions.csv", attach_predictions(rows, scores, predictions))
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
