#!/usr/bin/env python3
"""Create holdout DAS samples for evaluation without overlapping training raw files.

This script mirrors prepare_training_data.py, but writes samples to
training_data/processed_samples_test and excludes any raw HDF5 file already
listed in training_data/processed_manifest.csv.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py
import numpy as np

from data.prepare_training_data import (
    GB,
    DEFAULT_WINDOWS,
    append_manifest_row,
    build_candidates,
    choose_channel_starts,
    existing_processed_bytes,
    normalize_block,
    save_sample,
)


def load_used_raw_files(manifest_path: Path) -> set[tuple[str, str]]:
    if not manifest_path.exists():
        return set()

    used: set[tuple[str, str]] = set()
    with manifest_path.open(newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            date = row.get("date", "")
            source_filename = row.get("source_filename", "")
            if date and source_filename:
                used.add((date, source_filename))
    return used


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create processed DAS holdout samples from local raw HDF5 files."
    )
    parser.add_argument(
        "--processed-gb",
        "--gb",
        dest="processed_gb",
        type=float,
        required=True,
        help="Target size of processed test samples to create, in decimal GB.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("training_data"),
        help="Directory for processed test samples and manifests. Default: training_data",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("training_data/raw_data"),
        help="Directory containing raw .hdf5 files. Default: training_data/raw_data",
    )
    parser.add_argument(
        "--train-manifest",
        type=Path,
        default=None,
        help="Training manifest used to exclude raw files. Default: <output-dir>/processed_manifest.csv",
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
    samples_dir = output_dir / "processed_samples_test"
    raw_dir = args.raw_dir
    suffix = ".npy" if args.output_format == "npy" else ".npz"
    train_manifest_path = args.train_manifest or (output_dir / "processed_manifest.csv")
    test_manifest_path = output_dir / "processed_manifest_test.csv"

    output_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)
    if not raw_dir.exists():
        print(f"ERROR: raw directory does not exist: {raw_dir}", file=sys.stderr)
        return 2
    if not train_manifest_path.exists():
        print(f"ERROR: training manifest does not exist: {train_manifest_path}", file=sys.stderr)
        return 2

    excluded_train_raw_files = load_used_raw_files(train_manifest_path)
    excluded_test_raw_files = load_used_raw_files(test_manifest_path)
    excluded_raw_files = excluded_train_raw_files | excluded_test_raw_files

    current_bytes = existing_processed_bytes(samples_dir, suffix)
    print(f"Target processed test size: {target_bytes / GB:.2f} GB")
    print(f"Existing processed test size: {current_bytes / GB:.2f} GB")
    print(f"Training raw files excluded: {len(excluded_train_raw_files)}")
    print(f"Previously used test raw files excluded: {len(excluded_test_raw_files)}")
    if current_bytes >= target_bytes:
        print("Processed test directory already reached the requested size.")
        return 0

    all_candidates = build_candidates(args.dates, args.seed)
    candidates = [candidate for candidate in all_candidates if (candidate[0], candidate[1]) not in excluded_raw_files]
    skipped_overlap = len(all_candidates) - len(candidates)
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
                        test_manifest_path,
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

    print("Test preparation summary:")
    print(f"  Raw files excluded from training manifest: {len(excluded_train_raw_files)}")
    print(f"  Raw files excluded from prior test manifest: {len(excluded_test_raw_files)}")
    print(f"  Candidate raw files skipped due to overlap: {skipped_overlap}")
    print(f"  Missing raw files skipped: {missing_raw_files}")
    print(f"  Processed raw files: {processed_raw_files}")
    print(f"  Processed test samples: {processed_samples}")
    print(f"  Final processed test size: {current_bytes / GB:.2f} GB")
    print(f"  Samples directory: {samples_dir}")
    print(f"  Training manifest: {train_manifest_path}")
    print(f"  Test manifest: {test_manifest_path}")
    total_elapsed = time.perf_counter() - total_start
    print(f"  Total elapsed: {total_elapsed:.2f}s")
    print("  Timing breakdown:")
    for name, seconds in timing.items():
        pct = (seconds / total_elapsed * 100.0) if total_elapsed else 0.0
        print(f"    {name}: {seconds:.2f}s ({pct:.1f}%)")

    if current_bytes < target_bytes:
        print("WARN: exhausted non-overlapping candidates before reaching target processed test size", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
