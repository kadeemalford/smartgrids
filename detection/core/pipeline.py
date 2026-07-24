"""Utilities for lightweight DAS event detection and hyperparameter evaluation.

This module intentionally focuses on post-processing over already extracted
channel-time samples. It does not depend on large pretrained models or external
pipelines, making it suitable as a first optimization layer around the current
repository state.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


EPS = 1e-8
LOCAL_BAND_FEATURES: tuple[tuple[float, float], ...] = ((1.0, 3.0), (3.0, 6.0), (6.0, 8.0), (8.0, 12.0))


@dataclass
class DetectionConfig:
    p_threshold: float = 3.0
    s_threshold: float = 1.5
    semblance_win: float = 0.08
    semblance_order: int = 2
    weight_flag: bool = True
    min_interpick_distance: float = 0.15
    min_channels_with_support: int = 16
    bandpass_low_hz: float = 1.0
    bandpass_high_hz: float = 12.0

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LoadedSample:
    sample_id: str
    sample_path: Path
    block: np.ndarray
    dt: float
    source_time_epoch: float | None = None
    date: str = ""
    source_filename: str = ""

    @property
    def duration_s(self) -> float:
        return float(self.block.shape[1] * self.dt)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Cannot parse boolean value from {value!r}")


def sanitize_config(config: DetectionConfig, max_channels: int | None = None) -> DetectionConfig:
    clean = DetectionConfig(
        p_threshold=max(config.p_threshold, 0.1),
        s_threshold=max(config.s_threshold, 0.0),
        semblance_win=max(config.semblance_win, 0.005),
        semblance_order=max(int(config.semblance_order), 1),
        weight_flag=bool(config.weight_flag),
        min_interpick_distance=max(config.min_interpick_distance, 0.0),
        min_channels_with_support=max(int(config.min_channels_with_support), 1),
        bandpass_low_hz=max(config.bandpass_low_hz, 0.0),
        bandpass_high_hz=max(config.bandpass_high_hz, 0.0),
    )
    if clean.bandpass_high_hz <= clean.bandpass_low_hz:
        clean.bandpass_high_hz = clean.bandpass_low_hz + max(0.5, clean.bandpass_low_hz * 0.25)
    if max_channels is not None:
        clean.min_channels_with_support = min(clean.min_channels_with_support, max_channels)
    return clean


def load_config(path: Path | None) -> DetectionConfig:
    if path is None:
        return DetectionConfig()
    payload = json.loads(path.read_text())
    return DetectionConfig(
        p_threshold=float(payload.get("p_threshold", 3.0)),
        s_threshold=float(payload.get("s_threshold", 1.5)),
        semblance_win=float(payload.get("semblance_win", 0.08)),
        semblance_order=int(payload.get("semblance_order", 2)),
        weight_flag=parse_bool(payload.get("weight_flag", True)),
        min_interpick_distance=float(payload.get("min_interpick_distance", 0.15)),
        min_channels_with_support=int(payload.get("min_channels_with_support", 16)),
        bandpass_low_hz=float(payload.get("bandpass_low_hz", 1.0)),
        bandpass_high_hz=float(payload.get("bandpass_high_hz", 12.0)),
    )


def resolve_sample_path(sample_path_text: str, manifest_path: Path) -> Path:
    sample_path = Path(sample_path_text)
    if sample_path.is_absolute() and sample_path.exists():
        return sample_path
    if sample_path.exists():
        return sample_path.resolve()

    candidates = [
        Path.cwd() / sample_path,
        manifest_path.parent / sample_path,
        manifest_path.parent.parent / sample_path,
        manifest_path.parent / sample_path.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(f"Sample file listed in manifest was not found: {sample_path_text}")


def read_sample_array(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        array = np.load(path)
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as payload:
            if "data" in payload:
                array = payload["data"]
            else:
                raise ValueError(f"NPZ sample does not contain a 'data' array: {path}")
    else:
        raise ValueError(f"Unsupported sample format: {path}")

    if array.ndim != 2:
        raise ValueError(f"Expected [channels, time] array, got shape {array.shape} in {path}")
    return np.asarray(array, dtype=np.float32)


def load_manifest_rows(manifest_path: Path) -> list[dict[str, str]]:
    with manifest_path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def load_samples(
    samples_dir: Path,
    manifest_path: Path | None,
    sample_limit: int | None,
    default_dt: float | None,
) -> list[LoadedSample]:
    sample_paths = sorted(
        [path for path in samples_dir.glob("*.npy") if path.is_file()]
        + [path for path in samples_dir.glob("*.npz") if path.is_file()]
    )
    if sample_limit is not None:
        sample_paths = sample_paths[:sample_limit]

    rows_by_path: dict[Path, dict[str, str]] = {}
    rows_by_name: dict[str, dict[str, str]] = {}
    if manifest_path is not None and manifest_path.exists():
        for row in load_manifest_rows(manifest_path):
            sample_path_text = row.get("sample_path", "")
            if not sample_path_text:
                continue
            try:
                resolved = resolve_sample_path(sample_path_text, manifest_path)
            except FileNotFoundError:
                rows_by_name[Path(sample_path_text).name] = row
                continue
            rows_by_path[resolved] = row
            rows_by_name[resolved.name] = row

    loaded: list[LoadedSample] = []
    for path in sample_paths:
        row = rows_by_path.get(path.resolve()) or rows_by_name.get(path.name, {})
        dt_text = row.get("dt", "") if row else ""
        dt = float(dt_text) if dt_text not in {"", None} else default_dt
        if dt is None or dt <= 0:
            raise ValueError(
                f"Missing valid dt for sample {path}. Provide --manifest with dt metadata or --dt explicitly."
            )

        source_time_text = row.get("source_time_epoch", "") if row else ""
        source_time_epoch = float(source_time_text) if source_time_text not in {"", None} else None
        sample_id = row.get("sample_id", path.stem)
        loaded.append(
            LoadedSample(
                sample_id=str(sample_id),
                sample_path=path.resolve(),
                block=read_sample_array(path),
                dt=float(dt),
                source_time_epoch=source_time_epoch,
                date=row.get("date", "") if row else "",
                source_filename=row.get("source_filename", "") if row else "",
            )
        )
    return loaded


def moving_average(trace: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return trace.astype(np.float32, copy=False)
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(trace.astype(np.float32, copy=False), kernel, mode="same")


def moving_sum(trace: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return trace.astype(np.float32, copy=False)
    kernel = np.ones(window, dtype=np.float32)
    return np.convolve(trace.astype(np.float32, copy=False), kernel, mode="same")


def robust_scale(values: np.ndarray) -> float:
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return max(1.4826 * mad, float(np.std(values)), EPS)


def robust_positive_zscore(trace: np.ndarray) -> np.ndarray:
    median = float(np.median(trace))
    scale = robust_scale(trace)
    z = (trace - median) / scale
    return np.maximum(z, 0.0).astype(np.float32, copy=False)


def bandpass_filter_fft(block: np.ndarray, dt: float, low_hz: float, high_hz: float) -> np.ndarray:
    n_time = block.shape[1]
    freqs = np.fft.rfftfreq(n_time, d=dt)
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    spectrum = np.fft.rfft(block, axis=1)
    spectrum *= mask[np.newaxis, :]
    filtered = np.fft.irfft(spectrum, n=n_time, axis=1)
    return np.asarray(filtered, dtype=np.float32)


def safe_corrcoef(left: np.ndarray, right: np.ndarray) -> float:
    left_centered = left.astype(np.float64, copy=False) - float(np.mean(left))
    right_centered = right.astype(np.float64, copy=False) - float(np.mean(right))
    left_norm = float(np.linalg.norm(left_centered))
    right_norm = float(np.linalg.norm(right_centered))
    if left_norm <= EPS or right_norm <= EPS:
        return 0.0
    return float(np.dot(left_centered, right_centered) / (left_norm * right_norm))


def kurtosis_1d(trace: np.ndarray) -> float:
    centered = trace.astype(np.float64, copy=False) - float(np.mean(trace))
    variance = float(np.mean(np.square(centered)))
    if variance <= EPS:
        return 0.0
    fourth_moment = float(np.mean(np.power(centered, 4.0)))
    return fourth_moment / max(variance * variance, EPS)


def compute_relative_band_powers(trace: np.ndarray, dt: float) -> dict[str, float]:
    if trace.size <= 1:
        return {
            "band_1_3_rel_power": 0.0,
            "band_3_6_rel_power": 0.0,
            "band_6_8_rel_power": 0.0,
            "band_8_12_rel_power": 0.0,
            "band_6_8_to_1_12_ratio": 0.0,
        }

    freqs = np.fft.rfftfreq(trace.shape[0], d=dt)
    spectrum = np.fft.rfft(trace.astype(np.float32, copy=False))
    power = np.square(np.abs(spectrum)).astype(np.float64, copy=False)
    total_mask = (freqs >= LOCAL_BAND_FEATURES[0][0]) & (freqs <= LOCAL_BAND_FEATURES[-1][1])
    total_power = float(power[total_mask].sum())

    features: dict[str, float] = {}
    band_6_8_power = 0.0
    for low_hz, high_hz in LOCAL_BAND_FEATURES:
        band_mask = (freqs >= low_hz) & (freqs < high_hz)
        band_power = float(power[band_mask].sum())
        features[f"band_{int(low_hz)}_{int(high_hz)}_rel_power"] = band_power / max(total_power, EPS)
        if (low_hz, high_hz) == (6.0, 8.0):
            band_6_8_power = band_power

    features["band_6_8_to_1_12_ratio"] = band_6_8_power / max(total_power, EPS)
    return features


def contiguous_width(mask: np.ndarray, center_index: int) -> int:
    if not bool(mask[center_index]):
        return 0
    left = center_index
    right = center_index
    while left > 0 and bool(mask[left - 1]):
        left -= 1
    while right + 1 < mask.shape[0] and bool(mask[right + 1]):
        right += 1
    return right - left + 1


def fit_moveout(channel_indices: np.ndarray, pick_times_s: np.ndarray) -> tuple[float, float]:
    if channel_indices.size < 2:
        return 0.0, 0.0
    channels = channel_indices.astype(np.float64, copy=False)
    times = pick_times_s.astype(np.float64, copy=False)
    channels_centered = channels - float(np.mean(channels))
    denom = float(np.dot(channels_centered, channels_centered))
    if denom <= EPS:
        return 0.0, 0.0
    slope = float(np.dot(channels_centered, times - float(np.mean(times))) / denom)
    intercept = float(np.mean(times) - slope * np.mean(channels))
    predicted = slope * channels + intercept
    residual = float(np.sum(np.square(times - predicted)))
    total = float(np.sum(np.square(times - float(np.mean(times)))))
    if total <= EPS:
        return slope, 0.0
    return slope, max(0.0, 1.0 - residual / total)


def compute_semblance(env: np.ndarray, window: int) -> np.ndarray:
    n_channels = env.shape[0]
    sum_env = env.sum(axis=0)
    sum_env_sq = np.square(env).sum(axis=0)
    win_sum = moving_sum(sum_env, window)
    win_sum_sq = moving_sum(sum_env_sq, window)
    denom = n_channels * np.maximum(win_sum_sq, EPS)
    semblance = np.square(win_sum) / denom
    return np.asarray(np.clip(semblance, 0.0, 1.0), dtype=np.float32)


def find_peaks(trace: np.ndarray, threshold: float, min_distance: int) -> list[int]:
    peaks: list[int] = []
    last_peak = -10**9
    n = trace.shape[0]
    for index in range(n):
        value = float(trace[index])
        if value < threshold:
            continue
        left = float(trace[index - 1]) if index > 0 else -math.inf
        right = float(trace[index + 1]) if index + 1 < n else -math.inf
        if value < left or value < right:
            continue
        if peaks and index - last_peak < min_distance:
            if value > float(trace[last_peak]):
                peaks[-1] = index
                last_peak = index
            continue
        peaks.append(index)
        last_peak = index
    return peaks


def detect_events_in_block(sample: LoadedSample, config: DetectionConfig) -> dict[str, Any]:
    n_channels, n_time = sample.block.shape
    config = sanitize_config(config, max_channels=n_channels)
    window = max(1, int(round(config.semblance_win / sample.dt)))
    min_distance = max(1, int(round(config.min_interpick_distance / sample.dt)))

    filtered = bandpass_filter_fft(
        sample.block,
        dt=sample.dt,
        low_hz=config.bandpass_low_hz,
        high_hz=config.bandpass_high_hz,
    )
    abs_filtered = np.abs(filtered)
    channel_scales = np.maximum(
        np.asarray([robust_scale(channel) for channel in filtered], dtype=np.float32),
        EPS,
    )
    normalized = abs_filtered / channel_scales[:, np.newaxis]
    support_fraction_trace = moving_average((normalized >= config.p_threshold).mean(axis=0), window)
    energy_trace = moving_average(np.sqrt(np.mean(np.square(filtered), axis=0)), window)
    energy_z = robust_positive_zscore(energy_trace)
    semblance = compute_semblance(abs_filtered, window)

    score_trace = energy_z * np.power(semblance, config.semblance_order)
    if config.weight_flag:
        score_trace *= support_fraction_trace
    score_trace = np.asarray(score_trace, dtype=np.float32)

    peaks = find_peaks(score_trace, threshold=config.s_threshold, min_distance=min_distance)
    local_radius = max(window, min_distance)

    events: list[dict[str, Any]] = []
    for peak_index in peaks:
        left = max(0, peak_index - local_radius)
        right = min(n_time, peak_index + local_radius + 1)
        if right - left <= 1:
            continue

        local_normalized = normalized[:, left:right]
        local_filtered = filtered[:, left:right]
        local_peak_offsets = np.argmax(local_normalized, axis=1)
        local_peak_strength = local_normalized[np.arange(n_channels), local_peak_offsets]
        support_mask = local_peak_strength >= config.p_threshold
        support_count = int(support_mask.sum())
        if support_count < config.min_channels_with_support:
            continue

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
        top_quartile_energy_fraction = float(
            np.sum(np.sort(local_channel_energy)[-top_k:]) / max(total_channel_energy, EPS)
        )

        neighbor_corrs = [
            safe_corrcoef(local_filtered[channel_index], local_filtered[channel_index + 1])
            for channel_index in range(n_channels - 1)
        ]
        mean_neighbor_corr = float(np.mean(neighbor_corrs)) if neighbor_corrs else 0.0

        event_trace = (
            np.mean(local_filtered[support_mask], axis=0)
            if support_count > 0
            else np.mean(local_filtered, axis=0)
        )
        band_features = compute_relative_band_powers(event_trace, sample.dt)

        event_time_s = float(peak_index * sample.dt)
        event_time_epoch = None
        if sample.source_time_epoch is not None:
            event_time_epoch = float(sample.source_time_epoch + event_time_s)

        events.append(
            {
                "sample_id": sample.sample_id,
                "sample_path": str(sample.sample_path),
                "event_index": len(events),
                "event_time_s": event_time_s,
                "event_time_epoch": event_time_epoch,
                "dt": float(sample.dt),
                "sample_duration_s": float(sample.duration_s),
                "num_channels": int(n_channels),
                "score": float(score_trace[peak_index]),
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
                "peak_index": int(peak_index),
                "channel_pick_times_json": json.dumps(
                    {int(channel_index): float(pick_time) for channel_index, pick_time in zip(support_channel_indices, supported_pick_times, strict=False)}
                ),
                "support_channel_indices_json": json.dumps([int(channel_index) for channel_index in support_channel_indices]),
                "date": sample.date,
                "source_filename": sample.source_filename,
                **band_features,
            }
        )

    duration_s = sample.duration_s
    events_per_hour = len(events) / max(duration_s / 3600.0, EPS)
    sample_metrics = {
        "sample_id": sample.sample_id,
        "sample_path": str(sample.sample_path),
        "duration_s": duration_s,
        "num_channels": n_channels,
        "num_time_samples": n_time,
        "event_count": len(events),
        "events_per_hour": events_per_hour,
        "mean_event_score": float(np.mean([event["score"] for event in events])) if events else 0.0,
        "mean_event_semblance": float(np.mean([event["semblance"] for event in events])) if events else 0.0,
        "mean_event_support_fraction": float(np.mean([event["support_fraction"] for event in events])) if events else 0.0,
        "mean_pick_dispersion_s": float(np.mean([event["pick_dispersion_s"] for event in events])) if events else 0.0,
    }
    return {"events": events, "sample_metrics": sample_metrics}


def load_reference_events(reference_csv: Path | None) -> list[dict[str, Any]]:
    if reference_csv is None:
        return []
    with reference_csv.open(newline="") as fp:
        rows = list(csv.DictReader(fp))

    references: list[dict[str, Any]] = []
    for row in rows:
        record: dict[str, Any] = {
            "sample_id": row.get("sample_id", ""),
            "sample_path": row.get("sample_path", ""),
        }
        if row.get("event_time_epoch") not in {None, ""}:
            record["event_time_epoch"] = float(row["event_time_epoch"])
        if row.get("event_time_s") not in {None, ""}:
            record["event_time_s"] = float(row["event_time_s"])
        if row.get("event_time_index") not in {None, ""}:
            record["event_time_index"] = int(row["event_time_index"])
        references.append(record)
    return references


def _normalize_sample_locator(sample_id: Any, sample_path: Any) -> tuple[str, str]:
    sample_id_text = str(sample_id or "")
    sample_path_text = str(sample_path or "")
    sample_name = Path(sample_path_text).name if sample_path_text else ""
    return sample_id_text, sample_name


def _reference_key(reference: dict[str, Any]) -> tuple[str, str]:
    return _normalize_sample_locator(reference.get("sample_id"), reference.get("sample_path"))


def _event_key(event: dict[str, Any]) -> tuple[str, str]:
    return _normalize_sample_locator(event.get("sample_id"), event.get("sample_path"))


def _event_time_s(event: dict[str, Any], dt: float | None = None) -> float | None:
    if event.get("event_time_s") is not None:
        return float(event["event_time_s"])
    if event.get("event_time_index") is not None and dt is not None:
        return float(event["event_time_index"]) * dt
    return None


def match_events(
    detected_events: list[dict[str, Any]],
    reference_events: list[dict[str, Any]],
    samples_by_id: dict[str, LoadedSample],
    tolerance_s: float,
) -> dict[str, Any]:
    matched_pairs: list[dict[str, Any]] = []
    used_detection_indices: set[int] = set()
    detected_by_key: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
    for index, event in enumerate(detected_events):
        detected_by_key.setdefault(_event_key(event), []).append((index, event))

    tp = 0
    fn = 0
    for reference in reference_events:
        key = _reference_key(reference)
        candidates = detected_by_key.get(key, [])
        sample_dt = None
        sample_id = str(reference.get("sample_id", ""))
        if sample_id and sample_id in samples_by_id:
            sample_dt = samples_by_id[sample_id].dt
        ref_epoch = reference.get("event_time_epoch")
        ref_time_s = _event_time_s(reference, sample_dt)

        best_index = None
        best_error = None
        for detection_index, detection in candidates:
            if detection_index in used_detection_indices:
                continue
            if ref_epoch is not None and detection.get("event_time_epoch") is not None:
                error = abs(float(detection["event_time_epoch"]) - float(ref_epoch))
            elif ref_time_s is not None:
                error = abs(float(detection["event_time_s"]) - float(ref_time_s))
            else:
                continue
            if error <= tolerance_s and (best_error is None or error < best_error):
                best_error = error
                best_index = detection_index

        if best_index is None:
            fn += 1
            continue

        used_detection_indices.add(best_index)
        detection = detected_events[best_index]
        tp += 1
        matched_pairs.append(
            {
                "reference_index": tp + fn,
                "detection_index": best_index,
                "sample_id": detection["sample_id"],
                "sample_path": detection["sample_path"],
                "detected_event_time_s": detection["event_time_s"],
                "reference_event_time_s": ref_time_s,
                "time_error_s": best_error,
            }
        )

    fp = len(detected_events) - len(used_detection_indices)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)
    time_errors = [pair["time_error_s"] for pair in matched_pairs]
    mean_time_error_s = float(np.mean(time_errors)) if time_errors else None
    median_time_error_s = float(np.median(time_errors)) if time_errors else None
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_time_error_s": mean_time_error_s,
        "median_time_error_s": median_time_error_s,
        "matched_pairs": matched_pairs,
        "matched_detection_indices": sorted(used_detection_indices),
    }


def label_events_from_references(
    detected_events: list[dict[str, Any]],
    reference_events: list[dict[str, Any]],
    samples_by_id: dict[str, LoadedSample],
    tolerance_s: float,
    unmatched_label: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    matched = match_events(
        detected_events=detected_events,
        reference_events=reference_events,
        samples_by_id=samples_by_id,
        tolerance_s=tolerance_s,
    )
    pair_by_detection = {
        int(pair["detection_index"]): pair for pair in matched.get("matched_pairs", []) if "detection_index" in pair
    }

    labeled_events: list[dict[str, Any]] = []
    labeled_positive = 0
    labeled_negative = 0
    unlabeled = 0
    for detection_index, event in enumerate(detected_events):
        row = dict(event)
        pair = pair_by_detection.get(detection_index)
        if pair is not None:
            row["label"] = 1
            row["label_source"] = "reference_match"
            row["reference_event_time_s"] = pair.get("reference_event_time_s")
            row["time_error_to_reference_s"] = pair.get("time_error_s")
            labeled_positive += 1
        elif unmatched_label is not None:
            row["label"] = int(unmatched_label)
            row["label_source"] = "unmatched_detection"
            labeled_negative += int(unmatched_label == 0)
            labeled_positive += int(unmatched_label == 1)
        else:
            row["label"] = ""
            row["label_source"] = ""
            unlabeled += 1
        labeled_events.append(row)

    stats = {
        "labeled_positive": labeled_positive,
        "labeled_negative": labeled_negative,
        "unlabeled": unlabeled,
        "reference_event_count": len(reference_events),
        "matched_event_count": matched.get("tp", 0),
    }
    return labeled_events, stats


def compute_unsupervised_objective(summary: dict[str, Any]) -> float:
    event_score = math.tanh(float(summary.get("mean_event_score", 0.0)) / 10.0)
    coherence = clamp(float(summary.get("mean_event_semblance", 0.0)), 0.0, 1.0)
    support = clamp(float(summary.get("mean_event_support_fraction", 0.0)), 0.0, 1.0)
    rate_penalty = math.tanh(float(summary.get("events_per_hour", 0.0)) / 20.0)
    dispersion_penalty = clamp(float(summary.get("mean_pick_dispersion_s", 0.0)), 0.0, 1.0)
    objective = coherence + support + 0.5 * event_score - 0.5 * rate_penalty - 0.5 * dispersion_penalty
    if int(summary.get("total_events", 0)) == 0:
        objective -= 0.5
    return float(objective)


def compute_supervised_objective(summary: dict[str, Any], matched: dict[str, Any]) -> float:
    false_positives_per_hour = float(summary.get("false_positives_per_hour", 0.0))
    mean_time_error = float(matched.get("mean_time_error_s") or 0.0)
    coherence_bonus = clamp(float(summary.get("mean_event_semblance", 0.0)), 0.0, 1.0) * 0.1
    return float(
        float(matched.get("f1", 0.0))
        - 0.05 * math.log1p(false_positives_per_hour)
        - 0.1 * mean_time_error
        + coherence_bonus
    )


def evaluate_loaded_samples(
    samples: list[LoadedSample],
    config: DetectionConfig,
    reference_events: list[dict[str, Any]] | None = None,
    match_tolerance_s: float = 0.25,
) -> dict[str, Any]:
    reference_events = reference_events or []
    sample_metrics: list[dict[str, Any]] = []
    detected_events: list[dict[str, Any]] = []
    total_duration_s = 0.0
    for sample in samples:
        result = detect_events_in_block(sample, config)
        sample_metrics.append(result["sample_metrics"])
        detected_events.extend(result["events"])
        total_duration_s += sample.duration_s

    total_hours = max(total_duration_s / 3600.0, EPS)
    summary: dict[str, Any] = {
        "num_samples": len(samples),
        "total_duration_s": total_duration_s,
        "total_events": len(detected_events),
        "events_per_hour": len(detected_events) / total_hours,
        "mean_event_score": float(np.mean([row["mean_event_score"] for row in sample_metrics])) if sample_metrics else 0.0,
        "mean_event_semblance": float(np.mean([row["mean_event_semblance"] for row in sample_metrics])) if sample_metrics else 0.0,
        "mean_event_support_fraction": float(np.mean([row["mean_event_support_fraction"] for row in sample_metrics])) if sample_metrics else 0.0,
        "mean_pick_dispersion_s": float(np.mean([row["mean_pick_dispersion_s"] for row in sample_metrics])) if sample_metrics else 0.0,
        "config": sanitize_config(config).to_json_dict(),
    }

    metrics: dict[str, Any] = {}
    if reference_events:
        samples_by_id = {sample.sample_id: sample for sample in samples}
        matched = match_events(detected_events, reference_events, samples_by_id, match_tolerance_s)
        false_positives_per_hour = matched["fp"] / total_hours
        summary.update(
            {
                "false_positives_per_hour": false_positives_per_hour,
                "reference_event_count": len(reference_events),
                "matched_event_count": matched["tp"],
            }
        )
        objective = compute_supervised_objective(summary, matched)
        metrics = matched
    else:
        objective = compute_unsupervised_objective(summary)
    summary["objective"] = objective
    return {
        "summary": summary,
        "sample_metrics": sample_metrics,
        "events": detected_events,
        "reference_metrics": metrics,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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
