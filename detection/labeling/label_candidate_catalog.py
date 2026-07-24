#!/usr/bin/env python3
"""Apply the 0.5 s rule and create provisional labels for candidate review."""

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
    parser = argparse.ArgumentParser(description="Label candidate catalog with article-inspired provisional rules.")
    parser.add_argument("--candidate-csv", type=Path, required=True)
    parser.add_argument("--event-windows-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--review-queue-csv", type=Path, required=True)
    parser.add_argument("--refined-reference-csv", type=Path, required=True)
    parser.add_argument("--rule-threshold-s", type=float, default=0.5)
    parser.add_argument("--max-ambiguous-per-event", type=int, default=2)
    parser.add_argument("--high-band-ratio-threshold", type=float, default=0.35)
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def as_float(row: dict[str, str], key: str) -> float:
    value = row.get(key)
    if value in {None, ""}:
        return 0.0
    return float(value)


def candidate_rank(row: dict[str, str]) -> tuple[float, float, float, float]:
    return (
        as_float(row, "score"),
        as_float(row, "semblance"),
        as_float(row, "support_fraction"),
        -as_float(row, "band_6_8_to_1_12_ratio"),
    )


def main() -> int:
    args = parse_args()
    candidate_rows = read_csv_rows(args.candidate_csv)
    event_rows = read_csv_rows(args.event_windows_csv)
    event_by_id = {row["event_id"]: row for row in event_rows}

    grouped: dict[str, list[dict[str, str]]] = {}
    for row in candidate_rows:
        grouped.setdefault(row["event_id"], []).append(row)

    labeled_rows: list[dict[str, Any]] = []
    refined_rows: list[dict[str, Any]] = []
    review_queue: list[dict[str, Any]] = []

    positive_candidate_ids: set[str] = set()
    for event_meta in event_rows:
        event_id = event_meta["event_id"]
        rows = grouped.get(event_id, [])
        surviving = [row for row in rows if as_float(row, "support_time_span_s") > args.rule_threshold_s]
        surviving_sorted = sorted(surviving, key=candidate_rank, reverse=True)
        all_sorted = sorted(rows, key=candidate_rank, reverse=True)
        best_row = surviving_sorted[0] if surviving_sorted else (all_sorted[0] if all_sorted else None)
        if best_row is not None:
            positive_candidate_ids.add(best_row["candidate_id"])
            selection_reason = (
                "best_surviving_candidate_by_score_semblance_support_bandratio"
                if surviving_sorted
                else "best_table1_candidate_without_0p5s_survivor"
            )
            refined_rows.append(
                {
                    "event_id": event_id,
                    "wave_type": best_row.get("wave_type", ""),
                    "date": best_row.get("date", ""),
                    "table1_minute_utc": best_row.get("table1_minute_utc", ""),
                    "candidate_id": best_row["candidate_id"],
                    "refined_event_time_epoch": best_row.get("candidate_time_epoch", ""),
                    "refined_event_time_s": best_row.get("candidate_time_s", ""),
                    "sample_path": best_row.get("sample_path", ""),
                    "selection_reason": selection_reason,
                }
            )
        else:
            refined_rows.append(
                {
                    "event_id": event_id,
                    "wave_type": event_meta.get("wave_type", ""),
                    "date": event_meta.get("date", ""),
                    "table1_minute_utc": event_meta.get("table1_minute_utc", ""),
                    "candidate_id": "",
                    "refined_event_time_epoch": "",
                    "refined_event_time_s": "",
                    "sample_path": "",
                    "selection_reason": "no_surviving_candidate_after_rule_0p5s",
                }
            )

    for row in candidate_rows:
        labeled = dict(row)
        rejected = int(as_float(row, "support_time_span_s") <= args.rule_threshold_s)
        labeled["rule_0p5s_rejected"] = rejected
        if row["candidate_id"] in positive_candidate_ids:
            labeled["provisional_label"] = "positive"
            labeled["label_source"] = "table1_refined_auto"
        elif rejected:
            labeled["provisional_label"] = "negative"
            labeled["label_source"] = "rule_0p5s_negative"
        else:
            labeled["provisional_label"] = "ignored"
            labeled["label_source"] = "survivor_ambiguous"
        labeled_rows.append(labeled)

    review_candidate_ids: set[str] = set(positive_candidate_ids)
    for event_id, rows in grouped.items():
        surviving = [row for row in rows if as_float(row, "support_time_span_s") > args.rule_threshold_s]
        surviving_sorted = sorted(surviving, key=candidate_rank, reverse=True)
        for row in surviving_sorted[1 : 1 + max(args.max_ambiguous_per_event, 0)]:
            review_candidate_ids.add(row["candidate_id"])
        for row in surviving_sorted:
            if as_float(row, "band_6_8_to_1_12_ratio") >= args.high_band_ratio_threshold:
                review_candidate_ids.add(row["candidate_id"])

    labeled_by_id = {row["candidate_id"]: row for row in labeled_rows}
    for candidate_id in sorted(review_candidate_ids):
        row = labeled_by_id[candidate_id]
        review_queue.append(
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
                "review_label": "",
                "review_notes": "",
            }
        )

    write_csv(args.output_csv, labeled_rows)
    write_csv(args.review_queue_csv, review_queue)
    write_csv(args.refined_reference_csv, refined_rows)
    print(
        {
            "num_candidates": len(labeled_rows),
            "num_review_candidates": len(review_queue),
            "num_refined_events": len(refined_rows),
            "output_csv": str(args.output_csv),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
