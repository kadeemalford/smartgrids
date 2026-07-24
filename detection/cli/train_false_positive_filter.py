#!/usr/bin/env python3
"""Train and evaluate a lightweight false-positive filter for DAS event candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import sys

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from detection.core.false_positive_filter import (
    FEATURE_COLUMNS,
    build_feature_matrix,
    build_model,
    compute_binary_metrics,
    feature_importance_map,
    heuristic_accept,
    labels_from_rows,
    parse_label,
    predict_scores,
    read_csv_rows,
    split_rows_by_day_or_file,
    write_json,
)
from detection.core.pipeline import write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a lightweight classifier to reject false-positive DAS event candidates."
    )
    parser.add_argument("--features-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model-type",
        choices=["logistic_regression", "random_forest", "gradient_boosting", "xgboosting"],
        default="gradient_boosting",
    )
    parser.add_argument(
        "--holdout-fraction",
        type=float,
        default=0.3,
        help="Holdout split fraction by day/source file. Default: 0.3",
    )
    parser.add_argument(
        "--decision-threshold",
        type=float,
        default=0.5,
        help="Probability threshold used to accept candidates. Default: 0.5",
    )
    parser.add_argument("--seed", type=int, default=2024)
    return parser.parse_args()


def rows_with_labels(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [row for row in rows if parse_label(row.get("label")) is not None]


def attach_predictions(rows: list[dict[str, str]], scores: np.ndarray, predictions: np.ndarray) -> list[dict[str, str]]:
    enriched: list[dict[str, str]] = []
    for row, score, prediction in zip(rows, scores, predictions, strict=False):
        item = dict(row)
        item["filter_score"] = float(score)
        item["filter_accept"] = int(prediction)
        enriched.append(item)
    return enriched


def compute_fp_per_hour(rows: list[dict[str, str]], predictions: np.ndarray) -> float:
    if not rows:
        return 0.0
    duration_hours = sum(float(row.get("sample_duration_s", 0.0) or 0.0) for row in rows) / 3600.0
    duration_hours = max(duration_hours, 1e-8)
    labels = labels_from_rows(rows)
    false_positives = int(np.sum((labels == 0) & (predictions == 1)))
    return false_positives / duration_hours


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    labeled_rows = rows_with_labels(read_csv_rows(args.features_csv))
    if not labeled_rows:
        raise ValueError("No labeled rows found in features CSV.")

    train_rows, holdout_rows = split_rows_by_day_or_file(labeled_rows, args.holdout_fraction)
    if not train_rows or not holdout_rows:
        raise ValueError(
            "Holdout split produced an empty train or holdout partition. Adjust labels or --holdout-fraction."
        )

    x_train = build_feature_matrix(train_rows, FEATURE_COLUMNS)
    y_train = labels_from_rows(train_rows)
    x_holdout = build_feature_matrix(holdout_rows, FEATURE_COLUMNS)
    y_holdout = labels_from_rows(holdout_rows)

    train_positive_count = int(np.sum(y_train == 1))
    train_negative_count = int(np.sum(y_train == 0))
    holdout_positive_count = int(np.sum(y_holdout == 1))
    holdout_negative_count = int(np.sum(y_holdout == 0))
    if train_positive_count == 0 or train_negative_count == 0:
        raise ValueError("Training split must contain at least one positive and one negative labeled event.")
    if holdout_positive_count == 0 or holdout_negative_count == 0:
        raise ValueError("Holdout split must contain at least one positive and one negative labeled event.")

    model = build_model(args.model_type, args.seed)
    model.fit(x_train, y_train)

    train_scores = predict_scores(model, x_train)
    holdout_scores = predict_scores(model, x_holdout)
    threshold = float(args.decision_threshold)
    train_pred = (train_scores >= threshold).astype(np.int64)
    holdout_pred = (holdout_scores >= threshold).astype(np.int64)

    heuristic_train_pred = np.asarray([int(heuristic_accept(row)) for row in train_rows], dtype=np.int64)
    heuristic_holdout_pred = np.asarray([int(heuristic_accept(row)) for row in holdout_rows], dtype=np.int64)
    raw_train_pred = np.ones_like(y_train)
    raw_holdout_pred = np.ones_like(y_holdout)

    summary = {
        "dataset": {
            "features_csv": str(args.features_csv),
            "num_labeled_rows": len(labeled_rows),
            "train_rows": len(train_rows),
            "holdout_rows": len(holdout_rows),
            "train_positive_rows": train_positive_count,
            "train_negative_rows": train_negative_count,
            "holdout_positive_rows": holdout_positive_count,
            "holdout_negative_rows": holdout_negative_count,
        },
        "model": {
            "type": args.model_type,
            "decision_threshold": threshold,
            "seed": args.seed,
            "feature_columns": FEATURE_COLUMNS,
        },
        "train": {
            "raw_candidates": {
                **compute_binary_metrics(y_train, raw_train_pred),
                "false_positives_per_hour": compute_fp_per_hour(train_rows, raw_train_pred),
            },
            "heuristic_filter": {
                **compute_binary_metrics(y_train, heuristic_train_pred),
                "false_positives_per_hour": compute_fp_per_hour(train_rows, heuristic_train_pred),
            },
            "classifier": {
                **compute_binary_metrics(y_train, train_pred),
                "false_positives_per_hour": compute_fp_per_hour(train_rows, train_pred),
            },
        },
        "holdout": {
            "raw_candidates": {
                **compute_binary_metrics(y_holdout, raw_holdout_pred),
                "false_positives_per_hour": compute_fp_per_hour(holdout_rows, raw_holdout_pred),
            },
            "heuristic_filter": {
                **compute_binary_metrics(y_holdout, heuristic_holdout_pred),
                "false_positives_per_hour": compute_fp_per_hour(holdout_rows, heuristic_holdout_pred),
            },
            "classifier": {
                **compute_binary_metrics(y_holdout, holdout_pred),
                "false_positives_per_hour": compute_fp_per_hour(holdout_rows, holdout_pred),
            },
        },
        "feature_importance": feature_importance_map(model, FEATURE_COLUMNS),
    }

    train_predictions = attach_predictions(train_rows, train_scores, train_pred)
    holdout_predictions = attach_predictions(holdout_rows, holdout_scores, holdout_pred)
    write_csv(args.output_dir / "train_predictions.csv", train_predictions)
    write_csv(args.output_dir / "holdout_predictions.csv", holdout_predictions)

    model_payload = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "decision_threshold": threshold,
        "model_type": args.model_type,
    }
    with (args.output_dir / "model.pkl").open("wb") as fp:
        pickle.dump(model_payload, fp)

    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
