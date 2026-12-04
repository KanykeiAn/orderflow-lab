"""Record synchronised order-book rows to hourly gzip CSV files."""

from __future__ import annotations

import asyncio
import csv
import gzip
import logging
import time
from pathlib import Path

from .book import row_columns
from .stream import stream_rows
from .venues import Venue

log = logging.getLogger(__name__)


async def record(venue: Venue, symbol: str, out_dir: Path, depth: int, minutes: float | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = row_columns(depth)
    deadline = time.time() + minutes * 60 if minutes else None
    fh = writer = None
    current_hour = None
    n = 0
    try:
        async for row in stream_rows(venue, symbol, depth):
            hour = time.strftime("%Y%m%d_%H", time.gmtime(row["ts"] / 1000))
            if hour != current_hour:
                if fh:
                    fh.close()
                path = out_dir / f"{venue.name}_{symbol.lower()}_{hour}.csv.gz"
                new = not path.exists()
                fh = gzip.open(path, "at", newline="")
                writer = csv.DictWriter(fh, fieldnames=cols)
                if new:
                    writer.writeheader()
                current_hour = hour
                log.info("writing %s", path)
            writer.writerow(row)
            n += 1
            if n % 600 == 0:
                mid = (row["bid_px_1"] + row["ask_px_1"]) / 2
                log.info("%d rows recorded, mid=%.2f", n, mid)
            if deadline and time.time() >= deadline:
                break
    finally:
        if fh:
            fh.close()
    log.info("done: %d rows", n)


def run(venue: Venue, symbol: str, out_dir: Path, depth: int, minutes: float | None) -> None:
    asyncio.run(record(venue, symbol, out_dir, depth, minutes))
