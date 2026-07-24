#!/usr/bin/env python3
"""Extract event-centered windows from raw DAS HDF5 files for Table 1 events."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import h5py
import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from detection.core.pipeline import write_csv
from detection.labeling.file_grid import required_files_for_window


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract raw HDF5 windows around Table 1 events.")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--event-windows-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, required=True)
    parser.add_argument("--dataset", default="data")
    parser.add_argument("--target-sample-rate", type=float, default=25.0)
    parser.add_argument(
        "--channel-selection",
        choices=["evenly-spaced-15", "keep-all-channels"],
        default="evenly-spaced-15",
    )
    parser.add_argument(
        "--incomplete-window-policy",
        choices=["fail", "skip"],
        default="fail",
        help="What to do if a Table 1 window cannot be reconstructed from local HDF5 files. Default: fail.",
    )
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def locate_raw_path(raw_dir: Path, date: str, filename: str) -> Path | None:
    dated_path = raw_dir / date / filename
    if dated_path.exists():
        return dated_path
    flat_path = raw_dir / f"{date}_{filename}"
    if flat_path.exists():
        return flat_path
    return None


def candidate_filenames_for_window(date: str, start_epoch: float, end_epoch: float) -> list[str]:
    return required_files_for_window(date, start_epoch, end_epoch, padding_s=20)


def channel_indices_for_selection(n_channels: int, mode: str) -> np.ndarray:
    if mode == "keep-all-channels" or n_channels <= 15:
        return np.arange(n_channels, dtype=np.int32)
    indices = np.linspace(0, n_channels - 1, num=15)
    return np.unique(indices.astype(np.int32))


def lowpass_filter_fft(block_ct: np.ndarray, dt: float, cutoff_hz: float) -> np.ndarray:
    if cutoff_hz <= 0:
        return block_ct
    freqs = np.fft.rfftfreq(block_ct.shape[1], d=dt)
    mask = freqs <= cutoff_hz
    spectrum = np.fft.rfft(block_ct, axis=1)
    spectrum *= mask[np.newaxis, :]
    filtered = np.fft.irfft(spectrum, n=block_ct.shape[1], axis=1)
    return np.asarray(filtered, dtype=np.float32)


def load_window_from_files(
    raw_dir: Path,
    date: str,
    start_epoch: float,
    end_epoch: float,
    dataset_name: str,
    channel_selection: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    segments: list[tuple[float, float, np.ndarray, str]] = []
    dt: float | None = None
    dx = None
    unit = ""
    channel_indices: np.ndarray | None = None
    full_num_channels: int | None = None

    for filename in candidate_filenames_for_window(date, start_epoch, end_epoch):
        raw_path = locate_raw_path(raw_dir, date, filename)
        if raw_path is None:
            continue
        with h5py.File(raw_path, "r") as fp:
            if dataset_name not in fp:
                continue
            dataset = fp[dataset_name]
            if dataset.ndim != 2:
                continue
            if full_num_channels is None:
                full_num_channels = int(dataset.shape[1])
                channel_indices = channel_indices_for_selection(full_num_channels, channel_selection)
            elif int(dataset.shape[1]) != full_num_channels:
                raise ValueError(
                    f"Inconsistent channel count across files in event window for {date}: "
                    f"{full_num_channels} vs {dataset.shape[1]}"
                )

            file_start_epoch = float(fp["header/time"][()]) if "header/time" in fp else None
            file_dt = float(fp["header/dt"][()]) if "header/dt" in fp else None
            if file_start_epoch is None or file_dt is None or file_dt <= 0:
                continue
            file_end_epoch = file_start_epoch + dataset.shape[0] * file_dt
            if file_end_epoch <= start_epoch or file_start_epoch >= end_epoch:
                continue

            start_index = max(0, int(np.floor((start_epoch - file_start_epoch) / file_dt)))
            end_index = min(dataset.shape[0], int(np.ceil((end_epoch - file_start_epoch) / file_dt)))
            if end_index <= start_index:
                continue

            if channel_indices is None:
                continue
            block = np.asarray(dataset[start_index:end_index, channel_indices], dtype=np.float32)
            segment_start_epoch = file_start_epoch + start_index * file_dt
            segment_end_epoch = file_start_epoch + end_index * file_dt
            segments.append((segment_start_epoch, segment_end_epoch, block, filename))
            if dt is None:
                dt = file_dt
            elif abs(dt - file_dt) > 1e-9:
                raise ValueError(f"Inconsistent dt across files in event window for {date}: {dt} vs {file_dt}")
            dx = float(fp["header/dx"][()]) if "header/dx" in fp else dx
            if "header/unit" in fp:
                raw_unit = fp["header/unit"][()]
                unit = raw_unit.decode("utf-8", errors="replace") if isinstance(raw_unit, bytes) else str(raw_unit)

    if not segments or dt is None:
        raise FileNotFoundError(f"No raw HDF5 coverage found for date={date} window=({start_epoch}, {end_epoch}).")

    segments.sort(key=lambda item: item[0])
    pieces: list[np.ndarray] = []
    used_files: list[str] = []
    source_start_epoch = segments[0][0]
    previous_end_epoch = source_start_epoch
    gap_tolerance_s = dt * 1.5
    overlap_tolerance_s = dt * 0.5
    for segment_start_epoch, segment_end_epoch, block, filename in segments:
        if segment_start_epoch > previous_end_epoch + gap_tolerance_s:
            raise ValueError(
                f"Gap detected while reconstructing event window for {date}: "
                f"previous_end={previous_end_epoch}, next_start={segment_start_epoch}"
            )

        if segment_start_epoch < previous_end_epoch - overlap_tolerance_s:
            overlap_samples = int(round((previous_end_epoch - segment_start_epoch) / dt))
            if overlap_samples >= block.shape[0]:
                continue
            block = block[overlap_samples:, :]
            segment_start_epoch = previous_end_epoch

        if block.shape[0] == 0:
            continue

        pieces.append(block)
        used_files.append(filename)
        previous_end_epoch = segment_start_epoch + block.shape[0] * dt

    stacked = np.concatenate(pieces, axis=0)
    source_end_epoch = source_start_epoch + stacked.shape[0] * dt
    if source_start_epoch > start_epoch + gap_tolerance_s or source_end_epoch < end_epoch - gap_tolerance_s:
        raise ValueError(
            f"Incomplete raw coverage for date={date} window=({start_epoch}, {end_epoch}); "
            f"covered=({source_start_epoch}, {source_end_epoch})"
        )

    metadata = {
        "source_start_epoch": float(source_start_epoch),
        "source_end_epoch": float(source_end_epoch),
        "dt": float(dt),
        "dx": float(dx) if dx is not None else "",
        "unit": unit,
        "source_filenames": used_files,
        "full_num_channels": int(full_num_channels) if full_num_channels is not None else "",
        "channel_indices": channel_indices.tolist() if channel_indices is not None else [],
    }
    return stacked, metadata


def decimate_time_axis(block_ct: np.ndarray, dt: float, target_sample_rate: float) -> tuple[np.ndarray, float, int]:
    if target_sample_rate <= 0:
        return block_ct, dt, 1
    sample_rate = 1.0 / dt
    factor = max(1, int(round(sample_rate / target_sample_rate)))
    if factor == 1:
        return block_ct, dt, 1
    cutoff_hz = min(target_sample_rate * 0.48, sample_rate * 0.5)
    filtered = lowpass_filter_fft(block_ct, dt=dt, cutoff_hz=cutoff_hz)
    reduced = filtered[:, ::factor]
    return reduced, dt * factor, factor


def main() -> int:
    args = parse_args()
    rows = read_csv_rows(args.event_windows_csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    for row in rows:
        event_id = row["event_id"]
        wave_type = row["wave_type"]
        date = row["date"]
        search_start_epoch = float(row["search_start_epoch"])
        search_end_epoch = float(row["search_end_epoch"])
        try:
            raw_block_tc, raw_meta = load_window_from_files(
                raw_dir=args.raw_dir,
                date=date,
                start_epoch=search_start_epoch,
                end_epoch=search_end_epoch,
                dataset_name=args.dataset,
                channel_selection=args.channel_selection,
            )
        except (FileNotFoundError, ValueError) as exc:
            if args.incomplete_window_policy == "fail":
                raise
            print(f"WARN: skipping {event_id}: {exc}", file=sys.stderr)
            continue
        block_ct = raw_block_tc.T
        block_ct, decimated_dt, decimation_factor = decimate_time_axis(
            block_ct,
            dt=float(raw_meta["dt"]),
            target_sample_rate=args.target_sample_rate,
        )
        channel_indices = np.asarray(raw_meta["channel_indices"], dtype=np.int32)
        time_axis_s = np.arange(block_ct.shape[1], dtype=np.float32) * float(decimated_dt)

        sample_path = args.output_dir / f"{event_id}.npz"
        metadata = {
            "event_id": event_id,
            "wave_type": wave_type,
            "date": date,
            "table1_minute_utc": row["table1_minute_utc"],
            "search_start_epoch": search_start_epoch,
            "search_end_epoch": search_end_epoch,
            "source_start_epoch": raw_meta["source_start_epoch"],
            "source_end_epoch": raw_meta["source_end_epoch"],
            "dt": float(raw_meta["dt"]),
            "decimated_dt": float(decimated_dt),
            "dx": raw_meta["dx"],
            "unit": raw_meta["unit"],
            "source_filenames": raw_meta["source_filenames"],
            "decimation_factor": decimation_factor,
            "channel_selection": args.channel_selection,
            "full_num_channels": raw_meta["full_num_channels"],
            "channel_indices": raw_meta["channel_indices"],
        }
        np.savez_compressed(
            sample_path,
            data=block_ct.astype(np.float32, copy=False),
            time_axis_s=time_axis_s,
            channel_indices=channel_indices,
            metadata_json=json.dumps(metadata, sort_keys=True),
        )

        manifest_rows.append(
            {
                "sample_id": event_id,
                "event_id": event_id,
                "wave_type": wave_type,
                "date": date,
                "table1_minute_utc": row["table1_minute_utc"],
                "search_start_epoch": search_start_epoch,
                "search_end_epoch": search_end_epoch,
                "sample_path": str(sample_path.resolve()),
                "source_time_epoch": raw_meta["source_start_epoch"],
                "source_start_epoch": raw_meta["source_start_epoch"],
                "source_end_epoch": raw_meta["source_end_epoch"],
                "source_filename": ",".join(raw_meta["source_filenames"]),
                "dt": float(decimated_dt),
                "dx": raw_meta["dx"],
                "num_channels": int(block_ct.shape[0]),
                "num_time_samples": int(block_ct.shape[1]),
                "decimated_dt": float(decimated_dt),
                "selected_channels_mode": args.channel_selection,
            }
        )

    write_csv(args.manifest_out, manifest_rows)
    print({"num_samples": len(manifest_rows), "manifest_out": str(args.manifest_out), "output_dir": str(args.output_dir)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
