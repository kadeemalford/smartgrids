"""Shared DAS HDF5 filename grid helpers for Table 1 labeling."""

from __future__ import annotations

from data.prepare_training_data import DEFAULT_WINDOWS, seconds_to_filename


def align_to_file_grid(seconds: int, *, direction: str) -> int:
    """Align seconds-of-day to DAS filenames ending in 5 on a 10 s grid."""
    remainder = (seconds - 5) % 10
    if direction == "floor":
        return seconds - remainder
    if direction == "ceil":
        return seconds if remainder == 0 else seconds + (10 - remainder)
    raise ValueError(f"Unsupported direction: {direction}")


def iter_table1_file_seconds(date: str, start_s: int, end_s: int):
    if date == "20240506":
        day_start_s, _ = DEFAULT_WINDOWS[date]
        if start_s <= day_start_s <= end_s:
            yield day_start_s
        start_s = max(start_s, align_to_file_grid(day_start_s + 1, direction="ceil"))

    start_s = align_to_file_grid(start_s, direction="floor")
    end_s = align_to_file_grid(end_s, direction="ceil")
    yield from range(start_s, end_s + 1, 10)


def required_files_for_window(date: str, start_epoch: float, end_epoch: float, padding_s: int) -> list[str]:
    if date not in DEFAULT_WINDOWS:
        return []
    day_start_s, day_end_s = DEFAULT_WINDOWS[date]
    start_s = max(day_start_s, int(start_epoch % 86400) - padding_s)
    end_s = min(day_end_s, int(end_epoch % 86400) + padding_s)
    return [seconds_to_filename(second_of_day) for second_of_day in iter_table1_file_seconds(date, start_s, end_s)]
