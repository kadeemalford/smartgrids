#!/usr/bin/env python3
"""Download a random, time-distributed subset of OOI RCA 2024 DAS HDF5 files.

This script only downloads raw .hdf5 files. It does not inspect, crop, convert,
or otherwise prepare data for model training.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


BASE_URL = "http://piweb.ooirsn.uw.edu/das24/data"
GB = 1_000_000_000

# Filenames are HHMMSS.hdf5 and files are written every 10 seconds.
# The first and last dates are partial acquisition days.
DEFAULT_WINDOWS = {
    "20240506": (15 * 3600 + 57 * 60 + 34, 23 * 3600 + 59 * 60 + 55),
    "20240507": (5, 23 * 3600 + 59 * 60 + 55),
    "20240508": (5, 23 * 3600 + 59 * 60 + 55),
    "20240509": (5, 23 * 3600 + 59 * 60 + 55),
    "20240510": (5, 14 * 3600 + 50 * 60 + 35),
}


def iter_file_seconds(date: str, start: int, end: int):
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
            url = f"{BASE_URL}/{date}/dphi/{filename}"
            entries.append((date, filename, url))

        rng.shuffle(entries)
        per_date[date] = entries

    # Interleave shuffled dates so the subset is not concentrated in one day.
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


def existing_hdf5_bytes(output_dir: Path) -> int:
    if not output_dir.exists():
        return 0
    return sum(path.stat().st_size for path in output_dir.glob("**/*.hdf5") if path.is_file())


def download_file(url: str, destination: Path, timeout: int, chunk_size: int) -> int | None:
    request = Request(url, headers={"User-Agent": "smartgrids-das-downloader/1.0"})
    tmp_destination = destination.with_suffix(destination.suffix + ".part")

    try:
        with urlopen(request, timeout=timeout) as response:
            destination.parent.mkdir(parents=True, exist_ok=True)
            bytes_written = 0
            with tmp_destination.open("wb") as fp:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    fp.write(chunk)
                    bytes_written += len(chunk)

        tmp_destination.replace(destination)
        return bytes_written
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        if tmp_destination.exists():
            tmp_destination.unlink()
        print(f"WARN: could not download {url}: {exc}", file=sys.stderr)
        return None


def download_task(
    date: str,
    filename: str,
    url: str,
    local_path: Path,
    timeout: int,
    chunk_size: int,
) -> dict[str, str | int | float | None]:
    started = time.perf_counter()
    size = download_file(url, local_path, timeout=timeout, chunk_size=chunk_size)
    elapsed = time.perf_counter() - started
    return {
        "date": date,
        "filename": filename,
        "url": url,
        "local_path": str(local_path),
        "bytes": size,
        "elapsed": elapsed,
    }


def append_manifest_row(manifest_path: Path, row: dict[str, str | int]) -> None:
    write_header = not manifest_path.exists()
    with manifest_path.open("a", newline="") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=["date", "filename", "url", "local_path", "bytes", "downloaded_at"],
        )
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download random OOI DAS 2024 .hdf5 files until a target size is reached."
    )
    parser.add_argument(
        "--gb",
        type=float,
        required=True,
        help="Target amount of data to have in the output directory, in decimal GB.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("training_data/raw_data"),
        help="Directory where .hdf5 files will be stored. Default: training_data/raw_data",
    )
    parser.add_argument(
        "--dates",
        nargs="+",
        default=list(DEFAULT_WINDOWS.keys()),
        help="Dates to sample from. Default: 20240506 20240507 20240508 20240509 20240510",
    )
    parser.add_argument("--seed", type=int, default=2024, help="Random seed. Default: 2024")
    parser.add_argument("--timeout", type=int, default=60, help="HTTP timeout in seconds. Default: 60")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1024 * 1024,
        help="Download chunk size in bytes. Default: 1048576",
    )
    parser.add_argument(
        "--flat",
        action="store_true",
        help="Store all files directly in output-dir instead of output-dir/date/.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel downloads. Default: 4. Use 1 for sequential downloads.",
    )
    parser.add_argument(
        "--estimated-file-mb",
        type=float,
        default=71.3,
        help="Estimated size of one remote HDF5 file, used to avoid queue overshoot. Default: 71.3",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.gb <= 0:
        print("ERROR: --gb must be positive", file=sys.stderr)
        return 2
    if args.workers <= 0:
        print("ERROR: --workers must be positive", file=sys.stderr)
        return 2

    target_bytes = int(args.gb * GB)
    estimated_file_bytes = int(args.estimated_file_mb * 1_000_000)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path("training_data/download_manifest.csv")

    existing_bytes = existing_hdf5_bytes(output_dir)
    downloaded_bytes_total = 0
    print(f"Target: {target_bytes / GB:.2f} GB")
    print(f"Already present: {existing_bytes / GB:.2f} GB")
    if existing_bytes >= target_bytes:
        print("Output directory already reached the requested size.")
        return 0

    candidates = build_candidates(args.dates, args.seed)
    print(f"Candidate remote files: {len(candidates)}")

    attempted = 0
    downloaded = 0
    skipped_existing = 0
    total_start = time.perf_counter()

    def local_path_for(date: str, filename: str) -> Path:
        local_name = f"{date}_{filename}" if args.flat else filename
        return output_dir / local_name if args.flat else output_dir / date / local_name

    candidate_iter = iter(candidates)
    futures = set()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        while existing_bytes + downloaded_bytes_total < target_bytes:
            while len(futures) < args.workers and existing_bytes + downloaded_bytes_total < target_bytes:
                projected_total = existing_bytes + downloaded_bytes_total + len(futures) * estimated_file_bytes
                if futures and projected_total >= target_bytes:
                    break

                try:
                    date, filename, url = next(candidate_iter)
                except StopIteration:
                    break

                local_path = local_path_for(date, filename)
                if local_path.exists():
                    skipped_existing += 1
                    continue

                attempted += 1
                print(
                    f"Queueing {url} -> {local_path} "
                    f"({(existing_bytes + downloaded_bytes_total) / GB:.2f}/{target_bytes / GB:.2f} GB)",
                    flush=True,
                )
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
                    continue

                downloaded += 1
                downloaded_bytes_total += int(size)
                elapsed = float(result["elapsed"])
                mbps = (int(size) / 1_000_000 / elapsed) if elapsed else 0.0
                print(
                    f"Downloaded {result['filename']} "
                    f"{int(size) / 1_000_000:.1f} MB in {elapsed:.2f}s ({mbps:.2f} MB/s); "
                    f"total={(existing_bytes + downloaded_bytes_total) / GB:.2f}/{target_bytes / GB:.2f} GB",
                    flush=True,
                )
                append_manifest_row(
                    manifest_path,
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

    print("Download summary:")
    print(f"  Attempted: {attempted}")
    print(f"  Downloaded: {downloaded}")
    print(f"  Skipped existing: {skipped_existing}")
    final_bytes = existing_bytes + downloaded_bytes_total
    print(f"  Final size: {final_bytes / GB:.2f} GB")
    print(f"  Manifest: {manifest_path}")
    elapsed = time.perf_counter() - total_start
    avg_mbps = (downloaded_bytes_total / 1_000_000 / elapsed) if elapsed else 0.0
    print(f"  Elapsed: {elapsed:.2f}s")
    print(f"  Average new-download throughput: {avg_mbps:.2f} MB/s")

    if final_bytes < target_bytes:
        print("WARN: exhausted candidates before reaching target size", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
