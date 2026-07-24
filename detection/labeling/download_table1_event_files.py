#!/usr/bin/env python3
"""Download the raw HDF5 files required to cover Table 1 event windows."""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.download_training_data import BASE_URL, append_manifest_row, download_task
from detection.labeling.file_grid import required_files_for_window
from detection.labeling.extract_table1_event_windows import read_csv_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download raw HDF5 files covering Table 1 event windows.")
    parser.add_argument("--event-windows-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("training_data/raw_data"))
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=Path("training_data/download_manifest_table1.csv"),
    )
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--chunk-size", type=int, default=1024 * 1024)
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel downloads. Default: 4. Use 1 for sequential downloads.",
    )
    parser.add_argument("--padding-s", type=int, default=20)
    parser.add_argument(
        "--missing-policy",
        choices=("skip", "fail"),
        default="skip",
        help="What to do when a required remote HDF5 returns 404 or fails. Default: skip.",
    )
    parser.add_argument(
        "--missing-manifest-out",
        type=Path,
        default=Path("training_data/download_manifest_table1_missing.csv"),
        help="CSV listing remote files that could not be downloaded.",
    )
    return parser.parse_args()


def append_missing_manifest_row(manifest_path: Path, row: dict[str, str]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not manifest_path.exists()
    with manifest_path.open("a", newline="") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=["date", "filename", "url", "local_path", "reason"],
        )
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main() -> int:
    args = parse_args()
    if args.workers <= 0:
        print("ERROR: --workers must be positive", file=sys.stderr)
        return 2

    rows = read_csv_rows(args.event_windows_csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)

    required_pairs: set[tuple[str, str]] = set()
    for row in rows:
        date = row["date"]
        start_epoch = float(row["search_start_epoch"])
        end_epoch = float(row["search_end_epoch"])
        for filename in required_files_for_window(date, start_epoch, end_epoch, args.padding_s):
            required_pairs.add((date, filename))

    candidates = []
    skipped_existing = 0
    for date, filename in sorted(required_pairs):
        local_path = args.output_dir / date / filename
        if local_path.exists():
            skipped_existing += 1
            continue
        url = f"{BASE_URL}/{date}/dphi/{filename}"
        candidates.append((date, filename, url, local_path))

    attempted = len(candidates)
    downloaded = 0
    downloaded_bytes_total = 0
    missing = 0
    total_start = time.perf_counter()

    print(f"Required unique remote files: {len(required_pairs)}")
    print(f"Skipped existing: {skipped_existing}")
    print(f"Queueing downloads: {attempted}")
    print(f"Workers: {args.workers}")

    candidate_iter = iter(candidates)
    futures = set()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        while True:
            while len(futures) < args.workers:
                try:
                    date, filename, url, local_path = next(candidate_iter)
                except StopIteration:
                    break

                print(f"Queueing {url} -> {local_path}", flush=True)
                futures.add(
                    executor.submit(
                        download_task,
                        date,
                        filename,
                        url,
                        local_path,
                        args.timeout,
                        args.chunk_size,
                    )
                )

            if not futures:
                break

            done, futures = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                result = future.result()
                size = result["bytes"]
                if size is None:
                    missing += 1
                    append_missing_manifest_row(
                        args.missing_manifest_out,
                        {
                            "date": str(result["date"]),
                            "filename": str(result["filename"]),
                            "url": str(result["url"]),
                            "local_path": str(result["local_path"]),
                            "reason": "download_failed",
                        },
                    )
                    if args.missing_policy == "fail":
                        for pending in futures:
                            pending.cancel()
                        raise RuntimeError(f"Failed to download required file: {result['url']}")
                    print(
                        f"Missing {result['filename']} ({downloaded + missing}/{attempted} completed)",
                        flush=True,
                    )
                    continue

                downloaded += 1
                downloaded_bytes_total += int(size)
                elapsed = float(result["elapsed"])
                mbps = (int(size) / 1_000_000 / elapsed) if elapsed else 0.0
                total_elapsed = time.perf_counter() - total_start
                avg_mbps = (downloaded_bytes_total / 1_000_000 / total_elapsed) if total_elapsed else 0.0
                print(
                    f"Downloaded {result['filename']} "
                    f"{int(size) / 1_000_000:.1f} MB in {elapsed:.2f}s ({mbps:.2f} MB/s); "
                    f"completed={downloaded + missing}/{attempted}; avg={avg_mbps:.2f} MB/s",
                    flush=True,
                )
                append_manifest_row(
                    args.manifest_out,
                    {
                        "date": result["date"],
                        "filename": result["filename"],
                        "url": result["url"],
                        "local_path": result["local_path"],
                        "bytes": int(size),
                        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    },
                )

        for future in futures:
            future.cancel()

    total_elapsed = time.perf_counter() - total_start
    avg_mbps = (downloaded_bytes_total / 1_000_000 / total_elapsed) if total_elapsed else 0.0

    print(
        {
            "required_files": len(required_pairs),
            "attempted": attempted,
            "downloaded": downloaded,
            "skipped_existing": skipped_existing,
            "missing": missing,
            "downloaded_gb": round(downloaded_bytes_total / 1_000_000_000, 3),
            "elapsed_s": round(total_elapsed, 2),
            "average_mbps": round(avg_mbps, 2),
            "workers": args.workers,
            "output_dir": str(args.output_dir),
            "manifest_out": str(args.manifest_out),
            "missing_manifest_out": str(args.missing_manifest_out),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
