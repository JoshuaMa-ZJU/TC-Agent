"""Time parsing used only by data retrieval and evaluation code."""

from __future__ import annotations

from datetime import datetime

SUPPORTED_FORMATS = (
    "%Y%m%d_%H%M",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M",
)


def parse_time(value: str) -> datetime:
    text = value.strip()
    for fmt in SUPPORTED_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            pass
    raise ValueError(f"Unsupported time format: {value!r}")


def to_time_key(value: str | datetime) -> str:
    dt = value if isinstance(value, datetime) else parse_time(value)
    return dt.strftime("%Y%m%d_%H%M")
