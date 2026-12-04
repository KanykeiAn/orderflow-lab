"""Websocket transport: turns the raw Binance streams into consistent book rows.

Each yielded row is one depth update (~100 ms) with the top-N levels of a
synchronised book plus the aggressive buy/sell volume traded since the previous
row. The same generator feeds both the recorder and the live paper trader, so
research data and live inputs are produced by identical code.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import AsyncIterator

from .book import BookSynchronizer, book_to_row
from .venues import Venue

log = logging.getLogger(__name__)


def _fetch_snapshot(url: str) -> dict:
    import requests

    r = requests.get(url, timeout=10)
    if r.status_code == 451:
        raise SystemExit(
            "HTTP 451 from the exchange: this venue is unavailable from your location. "
            "From the US use --venue binanceus."
        )
    r.raise_for_status()
    return r.json()


async def stream_rows(venue: Venue, symbol: str, depth: int = 10) -> AsyncIterator[dict]:
    import websockets  # imported lazily so research/tests don't need it

    backoff = 1.0
    while True:
        sync = BookSynchronizer()
        buy_vol = sell_vol = 0.0
        n_trades = 0
        snap_task: asyncio.Task | None = None
        try:
            async with websockets.connect(
                venue.stream_url(symbol), ping_interval=20, max_size=2**23
            ) as ws:
                log.info("connected to %s %s", venue.name, symbol)
                backoff = 1.0
                async for raw in ws:
                    msg = json.loads(raw)
                    stream, d = msg.get("stream", ""), msg.get("data", {})

                    if stream.endswith("@aggTrade"):
                        q = float(d["q"])
                        # m == True: buyer is the maker, so the aggressor sold
                        if d["m"]:
                            sell_vol += q
                        else:
                            buy_vol += q
                        n_trades += 1
                        continue

                    changed = sync.on_event(d)

                    if sync.needs_snapshot:
                        if snap_task is None:
                            snap_task = asyncio.create_task(
                                asyncio.to_thread(_fetch_snapshot, venue.snapshot_url(symbol))
                            )
                        elif snap_task.done():
                            snap = snap_task.result()
                            snap_task = None
                            if sync.on_snapshot(snap):
                                log.info("book synced at update id %s", sync.last_u)
                                buy_vol = sell_vol = 0.0
                                n_trades = 0
                        continue

                    if not changed or sync.book.is_crossed():
                        continue
                    row = book_to_row(sync.book, depth, int(d.get("E", time.time() * 1000)))
                    if row is None:
                        continue
                    row.update(buy_vol=buy_vol, sell_vol=sell_vol, n_trades=n_trades)
                    buy_vol = sell_vol = 0.0
                    n_trades = 0
                    yield row
        except (SystemExit, KeyboardInterrupt, asyncio.CancelledError):
            raise
        except Exception as exc:  # network hiccup: reconnect with backoff
            log.warning("stream error: %s; reconnecting in %.0fs", exc, backoff)
            if snap_task is not None:
                snap_task.cancel()
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60.0)
