#!/usr/bin/env python3
"""Extract channel-block training samples from locally stored OOI DAS HDF5 files.

The output is a set of per-sample files containing raw channel subsets from each
10-second HDF5 file. This script intentionally avoids event labeling and any
model-specific transformations beyond optional simple normalization.

command-line example:
python3 prepare_training_data.py \
  --processed-gb 20 \
  --channels-per-sample 256 \
  --samples-per-file 4 \
  --output-format npy \
  --dtype float32 \
  --normalization none
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np


GB = 1_000_000_000

# Files are named HHMMSS.hdf5 and written every 10 seconds.
DEFAULT_WINDOWS = {
    "20240506": (15 * 3600 + 57 * 60 + 34, 23 * 3600 + 59 * 60 + 54),
    "20240507": (5, 23 * 3600 + 59 * 60 + 55),
    "20240508": (5, 23 * 3600 + 59 * 60 + 55),
    "20240509": (5, 23 * 3600 + 59 * 60 + 55),
    "20240510": (5, 14 * 3600 + 50 * 60 + 35),
}


def iter_file_seconds(date: str, start: int, end: int):
    # The first partial day has an initial file at 155734.hdf5, but the sequence
    # later aligns to names ending in ...05, ...15, etc. Keep that grid and let
    # missing early files fail normally.
    if date == "20240506":
        first_grid_time = ((start // 10) + 1) * 10 + 5
        yield start
        yield from range(first_grid_time, end + 1, 10)
        return

    yield from range(start, end + 1, 10)


def seconds_to_filename(seconds: int) -> str:
    hour = seconds // 3600
    minute = (seconds - hour * 3600) // 60
    second = seconds - hour * 3600 - minute * 60
    return f"{hour:02d}{minute:02d}{second:02d}.hdf5"


def build_candidates(dates: list[str], seed: int) -> list[tuple[str, str, str]]:
    rng = random.Random(seed)
    per_date: dict[str, list[tuple[str, str, str]]] = {}

    for date in dates:
        if date not in DEFAULT_WINDOWS:
            raise ValueError(f"Unsupported date {date!r}. Known dates: {', '.join(DEFAULT_WINDOWS)}")

        start, end = DEFAULT_WINDOWS[date]
        entries = []
        for seconds in iter_file_seconds(date, start, end):
            filename = seconds_to_filename(seconds)
            url = f"http://piweb.ooirsn.uw.edu/das24/data/{date}/dphi/{filename}"
            entries.append((date, filename, url))

        rng.shuffle(entries)
        per_date[date] = entries

    candidates: list[tuple[str, str, str]] = []
    active_dates = [date for date in dates if per_date[date]]
    while active_dates:
        rng.shuffle(active_dates)
        next_active = []
        for date in active_dates:
            if per_date[date]:
                candidates.append(per_date[date].pop())
            if per_date[date]:
                next_active.append(date)
        active_dates = next_active

    return candidates


def existing_processed_bytes(samples_dir: Path, suffix: str) -> int:
    if not samples_dir.exists():
        return 0
    return sum(path.stat().st_size for path in samples_dir.glob(f"*{suffix}") if path.is_file())


def normalize_block(block: np.ndarray, mode: str, eps: float) -> tuple[np.ndarray, dict[str, float]]:
    if mode == "none":
        return block, {}

    if mode == "global-standard":
        mean = float(block.mean())
        std = float(block.std())
        return ((block - mean) / (std + eps)).astype(np.float32, copy=False), {"mean": mean, "std": std}

    if mode == "channel-standard":
        mean = block.mean(axis=1, keepdims=True)
        std = block.std(axis=1, keepdims=True)
        normalized = ((block - mean) / (std + eps)).astype(np.float32, copy=False)
        return normalized, {"mean_mean": float(mean.mean()), "std_mean": float(std.mean())}

    raise ValueError(f"Unsupported normalization mode: {mode}")


def choose_channel_starts(
    rng: random.Random,
    n_channels: int,
    channels_per_sample: int,
    samples_per_file: int,
    mode: str,
) -> list[int]:
    max_start = n_channels - channels_per_sample
    if max_start < 0:
        raise ValueError(
            f"channels_per_sample={channels_per_sample} exceeds available channels={n_channels}"
        )

    if mode == "random":
        return [rng.randint(0, max_start) for _ in range(samples_per_file)]

    if mode == "even":
        if samples_per_file == 1:
            return [max_start // 2]
        return [round(i * max_start / (samples_per_file - 1)) for i in range(samples_per_file)]

    raise ValueError(f"Unsupported channel sampling mode: {mode}")


def save_sample(path: Path, block: np.ndarray, metadata: dict[str, str | int | float], fmt: str) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)

    if fmt == "npy":
        np.save(path, block)
    elif fmt == "npz":
        np.savez_compressed(path, data=block, metadata=json.dumps(metadata))
    else:
        raise ValueError(f"Unsupported output format: {fmt}")

    return path.stat().st_size


def append_manifest_row(manifest_path: Path, row: dict[str, str | int | float]) -> None:
    fieldnames = [
        "sample_id",
        "date",
        "source_filename",
        "source_url",
        "sample_path",
        "bytes",
        "start_channel",
        "end_channel",
        "num_channels",
        "num_time_samples",
        "dtype",
        "normalization",
        "source_time_epoch",
        "dt",
        "dx",
        "unit",
        "created_at",
    ]
    write_header = not manifest_path.exists()
    with manifest_path.open("a", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create processed DAS channel-block samples from local raw HDF5 files."
    )
    parser.add_argument(
        "--processed-gb",
        "--gb",
        dest="processed_gb",
        type=float,
        required=True,
        help="Target size of processed samples to create, in decimal GB.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("training_data"),
        help="Directory for processed samples and manifest. Default: training_data",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("training_data/raw_data"),
        help="Directory containing raw .hdf5 files downloaded by download_training_data.py. Default: training_data/raw_data",
    )
    parser.add_argument(
        "--dates",
        nargs="+",
        default=list(DEFAULT_WINDOWS.keys()),
        help="Dates to sample from. Default: all 2024 experiment dates.",
    )
    parser.add_argument("--seed", type=int, default=2024, help="Random seed. Default: 2024")
    parser.add_argument(
        "--channels-per-sample",
        type=int,
        default=256,
        help="Number of contiguous channels per processed sample. Default: 256",
    )
    parser.add_argument(
        "--samples-per-file",
        type=int,
        default=4,
        help="Number of channel blocks extracted from each downloaded HDF5 file. Default: 4",
    )
    parser.add_argument(
        "--channel-sampling",
        choices=["random", "even"],
        default="random",
        help="How to choose channel block starts inside each file. Default: random",
    )
    parser.add_argument(
        "--dataset",
        default="data",
        help="HDF5 dataset path containing DAS data. Default: data",
    )
    parser.add_argument(
        "--output-format",
        choices=["npy", "npz"],
        default="npy",
        help="Processed sample format. Default: npy",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "float16"],
        default="float32",
        help="Output data dtype. Default: float32",
    )
    parser.add_argument(
        "--normalization",
        choices=["none", "global-standard", "channel-standard"],
        default="none",
        help="Optional simple normalization before saving. Default: none",
    )
    parser.add_argument("--eps", type=float, default=1e-6, help="Normalization epsilon. Default: 1e-6")
    parser.add_argument(
        "--delete-raw-after-processing",
        action="store_true",
        help="Delete each raw HDF5 file after it has been processed. Default: keep raw files.",
    )
    parser.add_argument(
        "--profile-every",
        type=int,
        default=1,
        help="Print timing details every N processed raw files. Use 0 to disable. Default: 1",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.processed_gb <= 0:
        print("ERROR: --processed-gb/--gb must be positive", file=sys.stderr)
        return 2
    if args.channels_per_sample <= 0:
        print("ERROR: --channels-per-sample must be positive", file=sys.stderr)
        return 2
    if args.samples_per_file <= 0:
        print("ERROR: --samples-per-file must be positive", file=sys.stderr)
        return 2

    target_bytes = int(args.processed_gb * GB)
    output_dir = args.output_dir
    samples_dir = output_dir / "processed_samples"
    raw_dir = args.raw_dir
    suffix = ".npy" if args.output_format == "npy" else ".npz"
    manifest_path = output_dir / "processed_manifest.csv"

    output_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)
    if not raw_dir.exists():
        print(f"ERROR: raw directory does not exist: {raw_dir}", file=sys.stderr)
        return 2

    current_bytes = existing_processed_bytes(samples_dir, suffix)
    print(f"Target processed size: {target_bytes / GB:.2f} GB")
    print(f"Existing processed size: {current_bytes / GB:.2f} GB")
    if current_bytes >= target_bytes:
        print("Processed directory already reached the requested size.")
        return 0

    candidates = build_candidates(args.dates, args.seed)
    rng = random.Random(args.seed + 1)
    sample_id = len(list(samples_dir.glob(f"*{suffix}")))
    missing_raw_files = 0
    processed_samples = 0
    processed_raw_files = 0
    total_start = time.perf_counter()
    timing = {
        "open_metadata": 0.0,
        "read_extract": 0.0,
        "normalize_cast": 0.0,
        "save_sample": 0.0,
        "manifest": 0.0,
        "delete_raw": 0.0,
    }

    for date, filename, url in candidates:
        if current_bytes >= target_bytes:
            break

        raw_path = raw_dir / date / filename
        if not raw_path.exists():
            flat_raw_path = raw_dir / f"{date}_{filename}"
            raw_path = flat_raw_path if flat_raw_path.exists() else raw_path
        if not raw_path.exists():
            missing_raw_files += 1
            continue

        file_start = time.perf_counter()
        file_samples = 0
        try:
            t0 = time.perf_counter()
            with h5py.File(raw_path, "r") as fp:
                if args.dataset not in fp:
                    print(f"WARN: dataset {args.dataset!r} not found in {raw_path}", file=sys.stderr)
                    continue

                dataset = fp[args.dataset]
                if len(dataset.shape) != 2:
                    print(f"WARN: expected 2D dataset in {raw_path}, got {dataset.shape}", file=sys.stderr)
                    continue

                num_time_samples, num_channels = dataset.shape
                starts = choose_channel_starts(
                    rng,
                    n_channels=num_channels,
                    channels_per_sample=args.channels_per_sample,
                    samples_per_file=args.samples_per_file,
                    mode=args.channel_sampling,
                )

                source_time_epoch = float(fp["header/time"][()]) if "header/time" in fp else ""
                dt = float(fp["header/dt"][()]) if "header/dt" in fp else ""
                dx = float(fp["header/dx"][()]) if "header/dx" in fp else ""
                unit = fp["header/unit"][()] if "header/unit" in fp else b""
                if isinstance(unit, bytes):
                    unit = unit.decode("utf-8", errors="replace")
                timing["open_metadata"] += time.perf_counter() - t0

                for start_channel in starts:
                    if current_bytes >= target_bytes:
                        break

                    end_channel = start_channel + args.channels_per_sample
                    t0 = time.perf_counter()
                    block = dataset[:, start_channel:end_channel].T
                    block = np.asarray(block, dtype=np.float32)
                    timing["read_extract"] += time.perf_counter() - t0

                    t0 = time.perf_counter()
                    block, norm_stats = normalize_block(block, args.normalization, args.eps)
                    block = block.astype(args.dtype, copy=False)
                    timing["normalize_cast"] += time.perf_counter() - t0

                    sample_name = f"sample_{sample_id:08d}{suffix}"
                    sample_path = samples_dir / sample_name
                    metadata = {
                        "sample_id": sample_id,
                        "date": date,
                        "source_filename": filename,
                        "source_url": url,
                        "start_channel": start_channel,
                        "end_channel": end_channel,
                        "num_channels": args.channels_per_sample,
                        "num_time_samples": num_time_samples,
                        "dtype": str(block.dtype),
                        "normalization": args.normalization,
                        "norm_stats": norm_stats,
                        "source_time_epoch": source_time_epoch,
                        "dt": dt,
                        "dx": dx,
                        "unit": unit,
                    }
                    t0 = time.perf_counter()
                    sample_bytes = save_sample(sample_path, block, metadata, args.output_format)
                    timing["save_sample"] += time.perf_counter() - t0
                    current_bytes += sample_bytes
                    processed_samples += 1
                    file_samples += 1
                    t0 = time.perf_counter()
                    append_manifest_row(
                        manifest_path,
                        {
                            "sample_id": sample_id,
                            "date": date,
                            "source_filename": filename,
                            "source_url": url,
                            "sample_path": str(sample_path),
                            "bytes": sample_bytes,
                            "start_channel": start_channel,
                            "end_channel": end_channel,
                            "num_channels": args.channels_per_sample,
                            "num_time_samples": num_time_samples,
                            "dtype": str(block.dtype),
                            "normalization": args.normalization,
                            "source_time_epoch": source_time_epoch,
                            "dt": dt,
                            "dx": dx,
                            "unit": unit,
                            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        },
                    )
                    timing["manifest"] += time.perf_counter() - t0
                    sample_id += 1
        except (OSError, ValueError) as exc:
            print(f"WARN: could not process {raw_path}: {exc}", file=sys.stderr)
        finally:
            t0 = time.perf_counter()
            if args.delete_raw_after_processing and raw_path.exists():
                raw_path.unlink()
            timing["delete_raw"] += time.perf_counter() - t0

        if file_samples:
            processed_raw_files += 1
            if args.profile_every and processed_raw_files % args.profile_every == 0:
                elapsed = time.perf_counter() - file_start
                print(
                    "Timing "
                    f"file={date}/{filename} samples={file_samples} elapsed={elapsed:.2f}s "
                    f"processed={current_bytes / GB:.3f}/{target_bytes / GB:.3f}GB",
                    flush=True,
                )

    print("Preparation summary:")
    print(f"  Missing raw files skipped: {missing_raw_files}")
    print(f"  Processed raw files: {processed_raw_files}")
    print(f"  Processed samples: {processed_samples}")
    print(f"  Final processed size: {current_bytes / GB:.2f} GB")
    print(f"  Samples directory: {samples_dir}")
    print(f"  Manifest: {manifest_path}")
    total_elapsed = time.perf_counter() - total_start
    print(f"  Total elapsed: {total_elapsed:.2f}s")
    print("  Timing breakdown:")
    for name, seconds in timing.items():
        pct = (seconds / total_elapsed * 100.0) if total_elapsed else 0.0
        print(f"    {name}: {seconds:.2f}s ({pct:.1f}%)")

    if current_bytes < target_bytes:
        print("WARN: exhausted candidates before reaching target processed size", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
