"""Versioned Table 1 events from the reference article."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class Table1Event:
    wave_type: str
    utc_minute: str


TABLE1_EVENTS: tuple[Table1Event, ...] = (
    Table1Event("T", "2024/05/07 06:13"),
    Table1Event("T", "2024/05/07 06:14"),
    Table1Event("T", "2024/05/07 10:03"),
    Table1Event("T", "2024/05/07 16:46"),
    Table1Event("T", "2024/05/07 17:43"),
    Table1Event("T", "2024/05/07 21:53"),
    Table1Event("T", "2024/05/08 05:43"),
    Table1Event("T", "2024/05/08 10:03"),
    Table1Event("T", "2024/05/08 10:05"),
    Table1Event("T", "2024/05/08 10:06"),
    Table1Event("T", "2024/05/08 10:12"),
    Table1Event("T", "2024/05/08 10:15"),
    Table1Event("T", "2024/05/08 10:16"),
    Table1Event("T", "2024/05/08 11:40"),
    Table1Event("T", "2024/05/08 11:41"),
    Table1Event("T", "2024/05/08 12:53"),
    Table1Event("T", "2024/05/08 12:54"),
    Table1Event("T", "2024/05/08 13:09"),
    Table1Event("T", "2024/05/08 13:38"),
    Table1Event("T", "2024/05/08 13:39"),
    Table1Event("T", "2024/05/08 13:40"),
    Table1Event("T", "2024/05/08 15:24"),
    Table1Event("T", "2024/05/09 03:09"),
    Table1Event("T", "2024/05/09 04:04"),
    Table1Event("T", "2024/05/09 04:57"),
    Table1Event("T", "2024/05/09 21:35"),
    Table1Event("T", "2024/05/10 02:36"),
    Table1Event("S", "2024/05/10 02:49"),
    Table1Event("T", "2024/05/10 09:56"),
    Table1Event("T", "2024/05/10 11:50"),
    Table1Event("T", "2024/05/10 13:38"),
    Table1Event("T", "2024/05/10 13:39"),
)


def parse_table1_minute(text: str) -> datetime:
    return datetime.strptime(text, "%Y/%m/%d %H:%M").replace(tzinfo=timezone.utc)


def build_table1_rows(search_window_s: int) -> list[dict[str, str | int | float]]:
    half_window_s = float(search_window_s) / 2.0
    rows: list[dict[str, str | int | float]] = []
    for index, event in enumerate(TABLE1_EVENTS, start=1):
        minute_dt = parse_table1_minute(event.utc_minute)
        date = minute_dt.strftime("%Y%m%d")
        minute_epoch = float(minute_dt.timestamp())
        event_id = f"table1_{index:04d}_{event.wave_type.lower()}_{minute_dt.strftime('%Y%m%d_%H%M')}"
        rows.append(
            {
                "event_id": event_id,
                "wave_type": event.wave_type,
                "date": date,
                "table1_minute_utc": event.utc_minute,
                "search_start_epoch": minute_epoch - half_window_s,
                "search_end_epoch": minute_epoch + half_window_s,
                "search_window_s": int(search_window_s),
                "notes": "",
            }
        )
    return rows
