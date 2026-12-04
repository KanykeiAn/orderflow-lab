"""Local L2 order book and Binance snapshot+diff synchronisation.

The synchroniser is a pure state machine (no I/O) so that the exact rules
Binance documents for keeping a local book in sync can be unit-tested:

1. Buffer depth-diff events from the websocket.
2. Fetch a REST snapshot (``lastUpdateId``).
3. Drop buffered events with ``u <= lastUpdateId``.
4. The first applied event must satisfy ``U <= lastUpdateId + 1 <= u``.
5. Every following event must satisfy ``U == previous u + 1``; otherwise the
   book is invalid and must be re-synchronised from a new snapshot.
6. Quantities are absolute; a quantity of 0 removes the level.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Iterable, Sequence


Level = tuple[float, float]  # (price, quantity)


class OrderBook:
    """Price-level book holding absolute quantities per side."""

    def __init__(self) -> None:
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}

    def clear(self) -> None:
        self.bids.clear()
        self.asks.clear()

    @staticmethod
    def _apply(side: dict[float, float], updates: Iterable[Sequence[str | float]]) -> None:
        for px, qty in updates:
            p, q = float(px), float(qty)
            if q == 0.0:
                side.pop(p, None)
            else:
                side[p] = q

    def apply(self, bids: Iterable[Sequence], asks: Iterable[Sequence]) -> None:
        self._apply(self.bids, bids)
        self._apply(self.asks, asks)

    def top(self, depth: int) -> tuple[list[Level], list[Level]]:
        """Best ``depth`` levels: bids descending, asks ascending."""
        b = heapq.nlargest(depth, self.bids.items())
        a = heapq.nsmallest(depth, self.asks.items())
        return b, a

    def best(self) -> tuple[Level | None, Level | None]:
        b, a = self.top(1)
        return (b[0] if b else None), (a[0] if a else None)

    def is_crossed(self) -> bool:
        b, a = self.best()
        return b is not None and a is not None and b[0] >= a[0]


@dataclass
class BookSynchronizer:
    """Keeps an :class:`OrderBook` consistent with a Binance diff stream."""

    book: OrderBook = field(default_factory=OrderBook)
    synced: bool = False
    last_u: int | None = None
    resyncs: int = 0
    _buffer: list[dict] = field(default_factory=list)

    @property
    def needs_snapshot(self) -> bool:
        return not self.synced

    def on_event(self, evt: dict) -> bool:
        """Feed one depth-diff event. Returns True if the book changed and is valid."""
        if not self.synced:
            self._buffer.append(evt)
            return False
        if evt["u"] <= self.last_u:  # stale duplicate
            return False
        if evt["U"] != self.last_u + 1:
            self._invalidate()
            self._buffer.append(evt)
            return False
        self.book.apply(evt["b"], evt["a"])
        self.last_u = evt["u"]
        return True

    def on_snapshot(self, snap: dict) -> bool:
        """Apply a REST snapshot plus any buffered events.

        Returns True when the book is in sync. Returns False if the snapshot is
        older than the buffered stream (caller should fetch a newer snapshot).
        """
        last_id = int(snap["lastUpdateId"])
        if self._buffer and last_id < self._buffer[0]["U"] - 1:
            return False  # snapshot too old: we would have a gap
        self.book.clear()
        self.book.apply(snap["bids"], snap["asks"])
        self.last_u = last_id
        pending = [e for e in self._buffer if e["u"] > last_id]
        self._buffer.clear()
        if pending:
            first = pending[0]
            if not (first["U"] <= last_id + 1 <= first["u"]):
                self._invalidate()
                return False
        self.synced = True
        if pending:
            # the bridging event may start before lastUpdateId+1, so apply it without the U == u+1 check
            self.book.apply(pending[0]["b"], pending[0]["a"])
            self.last_u = pending[0]["u"]
        for idx, e in enumerate(pending[1:], start=1):
            self.on_event(e)
            if not self.synced:
                # gap inside the buffer: keep the rest buffered for the next snapshot
                self._buffer = pending[idx:]
                return False
        return True

    def _invalidate(self) -> None:
        self.synced = False
        self.resyncs += 1
        self._buffer.clear()
        self.book.clear()


def book_to_row(book: OrderBook, depth: int, ts_ms: int) -> dict | None:
    """Flatten the top ``depth`` levels into a row. None if a side is too thin."""
    b, a = book.top(depth)
    if len(b) < depth or len(a) < depth:
        return None
    row: dict = {"ts": ts_ms}
    for i, (px, qty) in enumerate(b, 1):
        row[f"bid_px_{i}"] = px
        row[f"bid_sz_{i}"] = qty
    for i, (px, qty) in enumerate(a, 1):
        row[f"ask_px_{i}"] = px
        row[f"ask_sz_{i}"] = qty
    return row


def row_columns(depth: int) -> list[str]:
    cols = ["ts"]
    cols += [f"bid_px_{i}" for i in range(1, depth + 1)]
    cols += [f"bid_sz_{i}" for i in range(1, depth + 1)]
    cols += [f"ask_px_{i}" for i in range(1, depth + 1)]
    cols += [f"ask_sz_{i}" for i in range(1, depth + 1)]
    cols += ["buy_vol", "sell_vol", "n_trades"]
    return cols
