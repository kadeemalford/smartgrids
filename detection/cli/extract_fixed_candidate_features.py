#!/usr/bin/env python3
"""Recompute candidate features at fixed candidate positions.

The permissive detector is not rerun here. Instead, candidate identifiers,
labels and peak indices from an existing CSV are preserved while the feature
values are recomputed from another sample manifest, e.g. VQ-VAE reconstructions.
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

from detection.cli.evaluate_detection_pipeline import apply_overrides  # noqa: E402
from detection.core.pipeline import (  # noqa: E402
    EPS,
    LoadedSample,
    bandpass_filter_fft,
    compute_relative_band_powers,
    compute_semblance,
    contiguous_width,
    fit_moveout,
    kurtosis_1d,
    load_config,
    moving_average,
    read_sample_array,
    resolve_sample_path,
    robust_positive_zscore,
    robust_scale,
    safe_corrcoef,
    sanitize_config,
    write_csv,
)


FEATURE_KEYS = {
    "event_index",
    "event_time_s",
    "event_time_epoch",
    "dt",
    "sample_duration_s",
    "num_channels",
    "score",
    "energy_z",
    "energy_rms",
    "semblance",
    "support_count",
    "support_fraction",
    "pick_dispersion_s",
    "support_time_span_s",
    "peak_width_s",
    "peak_to_background",
    "peak_to_second_peak",
    "local_kurtosis",
    "mean_neighbor_corr",
    "moveout_slope_s_per_channel",
    "moveout_r2",
    "max_channel_energy_fraction",
    "top_quartile_energy_fraction",
    "peak_index",
    "channel_pick_times_json",
    "support_channel_indices_json",
    "band_1_3_rel_power",
    "band_3_6_rel_power",
    "band_6_8_rel_power",
    "band_8_12_rel_power",
    "band_6_8_to_1_12_ratio",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recompute features for fixed DAS event candidates.")
    parser.add_argument("--candidate-csv", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, default=None)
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


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def load_samples_from_manifest(manifest_path: Path) -> dict[str, LoadedSample]:
    samples: dict[str, LoadedSample] = {}
    for row in read_csv_rows(manifest_path):
        sample_id = row["sample_id"]
        sample_path = resolve_sample_path(row["sample_path"], manifest_path)
        source_time_text = row.get("source_time_epoch", "")
        source_time_epoch = float(source_time_text) if source_time_text not in {"", None} else None
        samples[sample_id] = LoadedSample(
            sample_id=sample_id,
            sample_path=sample_path,
            block=read_sample_array(sample_path),
            dt=float(row["dt"]),
            source_time_epoch=source_time_epoch,
            date=row.get("date", ""),
            source_filename=row.get("source_filename", ""),
        )
    return samples


def prepare_context(sample: LoadedSample, config: Any) -> dict[str, Any]:
    n_channels, _ = sample.block.shape
    config = sanitize_config(config, max_channels=n_channels)
    window = max(1, int(round(config.semblance_win / sample.dt)))
    min_distance = max(1, int(round(config.min_interpick_distance / sample.dt)))
    filtered = bandpass_filter_fft(sample.block, sample.dt, config.bandpass_low_hz, config.bandpass_high_hz)
    abs_filtered = np.abs(filtered)
    channel_scales = np.maximum(np.asarray([robust_scale(channel) for channel in filtered], dtype=np.float32), EPS)
    normalized = abs_filtered / channel_scales[:, np.newaxis]
    support_fraction_trace = moving_average((normalized >= config.p_threshold).mean(axis=0), window)
    energy_trace = moving_average(np.sqrt(np.mean(np.square(filtered), axis=0)), window)
    energy_z = robust_positive_zscore(energy_trace)
    semblance = compute_semblance(abs_filtered, window)
    score_trace = energy_z * np.power(semblance, config.semblance_order)
    if config.weight_flag:
        score_trace *= support_fraction_trace
    return {
        "config": config,
        "window": window,
        "min_distance": min_distance,
        "filtered": filtered,
        "normalized": normalized,
        "energy_trace": energy_trace,
        "energy_z": energy_z,
        "semblance": semblance,
        "score_trace": np.asarray(score_trace, dtype=np.float32),
    }


def fixed_event_features(sample: LoadedSample, context: dict[str, Any], peak_index: int, event_index: int) -> dict[str, Any]:
    n_channels, n_time = sample.block.shape
    peak_index = int(max(0, min(n_time - 1, peak_index)))
    config = context["config"]
    local_radius = max(int(context["window"]), int(context["min_distance"]))
    left = max(0, peak_index - local_radius)
    right = min(n_time, peak_index + local_radius + 1)
    if right - left <= 1:
        left = max(0, peak_index - 1)
        right = min(n_time, peak_index + 2)

    filtered = context["filtered"]
    normalized = context["normalized"]
    score_trace = context["score_trace"]
    energy_trace = context["energy_trace"]
    energy_z = context["energy_z"]
    semblance = context["semblance"]

    local_normalized = normalized[:, left:right]
    local_filtered = filtered[:, left:right]
    local_peak_offsets = np.argmax(local_normalized, axis=1)
    local_peak_strength = local_normalized[np.arange(n_channels), local_peak_offsets]
    support_mask = local_peak_strength >= config.p_threshold
    support_count = int(support_mask.sum())
    pick_indices = local_peak_offsets + left
    pick_times_s = pick_indices.astype(np.float32) * sample.dt
    supported_pick_times = pick_times_s[support_mask]
    pick_dispersion_s = float(np.std(supported_pick_times)) if support_count > 1 else 0.0
    support_time_span_s = (
        float(np.max(supported_pick_times) - np.min(supported_pick_times)) if support_count > 1 else 0.0
    )
    support_channel_indices = np.flatnonzero(support_mask).astype(np.int32, copy=False)
    moveout_slope_s_per_channel, moveout_r2 = fit_moveout(support_channel_indices, supported_pick_times)

    local_score = score_trace[left:right]
    local_energy = energy_trace[left:right]
    peak_offset = peak_index - left
    peak_score = float(score_trace[peak_index])
    background_score = float(np.median(local_score)) if local_score.size else 0.0
    peak_to_background = peak_score / max(background_score, EPS)
    if local_score.size >= 2:
        sorted_scores = np.sort(local_score.astype(np.float64, copy=False))
        second_peak = float(sorted_scores[-2])
    else:
        second_peak = 0.0
    peak_to_second_peak = peak_score / max(second_peak, EPS)
    width_samples = contiguous_width(local_score >= (0.5 * peak_score), peak_offset) if peak_score > 0 else 0
    peak_width_s = float(width_samples * sample.dt)
    local_kurtosis = kurtosis_1d(local_energy)

    local_channel_energy = np.mean(np.square(local_filtered), axis=1)
    total_channel_energy = float(np.sum(local_channel_energy))
    max_channel_energy_fraction = float(np.max(local_channel_energy) / max(total_channel_energy, EPS))
    top_k = max(1, int(math.ceil(n_channels * 0.25)))
    top_quartile_energy_fraction = float(np.sum(np.sort(local_channel_energy)[-top_k:]) / max(total_channel_energy, EPS))
    neighbor_corrs = [safe_corrcoef(local_filtered[index], local_filtered[index + 1]) for index in range(n_channels - 1)]
    mean_neighbor_corr = float(np.mean(neighbor_corrs)) if neighbor_corrs else 0.0
    event_trace = np.mean(local_filtered[support_mask], axis=0) if support_count > 0 else np.mean(local_filtered, axis=0)
    band_features = compute_relative_band_powers(event_trace, sample.dt)
    event_time_s = float(peak_index * sample.dt)
    event_time_epoch = float(sample.source_time_epoch + event_time_s) if sample.source_time_epoch is not None else ""

    return {
        "sample_id": sample.sample_id,
        "sample_path": str(sample.sample_path),
        "event_index": int(event_index),
        "event_time_s": event_time_s,
        "event_time_epoch": event_time_epoch,
        "dt": float(sample.dt),
        "sample_duration_s": float(sample.duration_s),
        "num_channels": int(n_channels),
        "score": peak_score,
        "energy_z": float(energy_z[peak_index]),
        "energy_rms": float(energy_trace[peak_index]),
        "semblance": float(semblance[peak_index]),
        "support_count": support_count,
        "support_fraction": float(support_count / n_channels),
        "pick_dispersion_s": pick_dispersion_s,
        "support_time_span_s": support_time_span_s,
        "peak_width_s": peak_width_s,
        "peak_to_background": peak_to_background,
        "peak_to_second_peak": peak_to_second_peak,
        "local_kurtosis": local_kurtosis,
        "mean_neighbor_corr": mean_neighbor_corr,
        "moveout_slope_s_per_channel": moveout_slope_s_per_channel,
        "moveout_r2": moveout_r2,
        "max_channel_energy_fraction": max_channel_energy_fraction,
        "top_quartile_energy_fraction": top_quartile_energy_fraction,
        "peak_index": peak_index,
        "channel_pick_times_json": json.dumps(
            {int(channel): float(pick_time) for channel, pick_time in zip(support_channel_indices, supported_pick_times, strict=False)}
        ),
        "support_channel_indices_json": json.dumps([int(channel) for channel in support_channel_indices]),
        **band_features,
    }


def main() -> int:
    args = parse_args()
    config = sanitize_config(apply_overrides(load_config(args.config), args))
    rows = read_csv_rows(args.candidate_csv)
    samples = load_samples_from_manifest(args.manifest)
    contexts = {sample_id: prepare_context(sample, config) for sample_id, sample in samples.items()}

    output_rows: list[dict[str, Any]] = []
    missing_samples = 0
    for row in rows:
        sample_id = row["sample_id"]
        sample = samples.get(sample_id)
        if sample is None:
            missing_samples += 1
            continue
        peak_index = int(float(row.get("peak_index") or 0))
        event_index = int(float(row.get("event_index") or 0))
        features = fixed_event_features(sample, contexts[sample_id], peak_index, event_index)
        output = dict(row)
        output["source_sample_path"] = row.get("sample_path", "")
        for key in FEATURE_KEYS:
            if key in features:
                output[key] = features[key]
        output["candidate_time_s"] = features["event_time_s"]
        output["candidate_time_epoch"] = features["event_time_epoch"]
        output["feature_source"] = "fixed_candidate_recomputed"
        output_rows.append(output)

    write_csv(args.output_csv, output_rows)
    summary = {
        "candidate_csv": str(args.candidate_csv),
        "manifest": str(args.manifest),
        "output_csv": str(args.output_csv),
        "input_rows": len(rows),
        "output_rows": len(output_rows),
        "missing_samples": missing_samples,
        "config": sanitize_config(config).to_json_dict(),
    }
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
