#!/usr/bin/env python3
"""Merge provisional labels and manual review into a final training CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from detection.core.pipeline import write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export final labeled training set for the false-positive filter.")
    parser.add_argument("--candidate-csv", type=Path, required=True)
    parser.add_argument("--review-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def normalize_label(value: str) -> str:
    text = (value or "").strip().lower()
    if text in {"1", "positive", "positivo", "event", "keep"}:
        return "positive"
    if text in {"0", "negative", "negativo", "noise", "reject"}:
        return "negative"
    if text in {"ignored", "ignore", "ignorado", "skip", ""}:
        return "ignored"
    raise ValueError(f"Unsupported review label: {value!r}")


def main() -> int:
    args = parse_args()
    candidate_rows = read_csv_rows(args.candidate_csv)
    review_rows = read_csv_rows(args.review_csv)
    review_by_id = {row["candidate_id"]: row for row in review_rows}

    exported_rows: list[dict[str, Any]] = []
    for row in candidate_rows:
        exported = dict(row)
        review = review_by_id.get(row["candidate_id"])
        raw_review_label = review.get("review_label", "") if review else ""
        has_explicit_review_label = bool(str(raw_review_label or "").strip())
        review_label = normalize_label(raw_review_label)
        provisional_label = normalize_label(row.get("provisional_label", "ignored"))

        if has_explicit_review_label:
            final_label = review_label
            label_source = review.get("review_source", "") if review else ""
            if not label_source:
                label_source = f"manual_{review_label}"
        else:
            final_label = provisional_label
            label_source = row.get("label_source", "")

        exported["label"] = final_label
        exported["label_source"] = label_source
        exported["notes"] = review.get("review_notes", "") if review else ""
        exported_rows.append(exported)

    write_csv(args.output_csv, exported_rows)
    print({"num_rows": len(exported_rows), "output_csv": str(args.output_csv)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
