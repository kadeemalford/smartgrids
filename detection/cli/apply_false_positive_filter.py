#!/usr/bin/env python3
"""Apply a trained lightweight false-positive filter to detection candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from detection.core.false_positive_filter import build_feature_matrix, predict_scores, read_csv_rows, write_json
from detection.core.pipeline import write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply a trained lightweight classifier to accept/reject DAS event candidates."
    )
    parser.add_argument("--features-csv", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument(
        "--decision-threshold",
        type=float,
        default=None,
        help="Optional override for the stored decision threshold.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = read_csv_rows(args.features_csv)
    with args.model.open("rb") as fp:
        payload = pickle.load(fp)

    model = payload["model"]
    feature_columns = list(payload["feature_columns"])
    threshold = float(args.decision_threshold) if args.decision_threshold is not None else float(payload["decision_threshold"])

    features = build_feature_matrix(rows, feature_columns)
    scores = predict_scores(model, features)

    accepted_rows = []
    rejected_rows = []
    for row, score in zip(rows, scores, strict=False):
        enriched = dict(row)
        enriched["filter_score"] = float(score)
        enriched["filter_accept"] = int(score >= threshold)
        if enriched["filter_accept"] == 1:
            accepted_rows.append(enriched)
        else:
            rejected_rows.append(enriched)

    write_csv(args.output_csv, accepted_rows)
    write_csv(args.output_csv.with_name(args.output_csv.stem + "_rejected.csv"), rejected_rows)

    summary = {
        "features_csv": str(args.features_csv),
        "model": str(args.model),
        "output_csv": str(args.output_csv),
        "decision_threshold": threshold,
        "total_candidates": len(rows),
        "accepted_candidates": len(accepted_rows),
        "rejected_candidates": len(rejected_rows),
    }
    if args.summary_json is not None:
        write_json(args.summary_json, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
