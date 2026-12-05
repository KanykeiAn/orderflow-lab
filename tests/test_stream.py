"""Exercise the websocket transport against a fake exchange feed (no network)."""

import asyncio
import json
import sys
import types

from orderflow_lab import stream
from orderflow_lab.venues import VENUES


def _depth(U, u, E, b=(), a=()):
    return json.dumps({"stream": "btcusdt@depth@100ms",
                       "data": {"e": "depthUpdate", "E": E, "U": U, "u": u, "b": b, "a": a}})


def _trade(q, maker):
    return json.dumps({"stream": "btcusdt@aggTrade", "data": {"q": str(q), "m": maker}})


MESSAGES = [
    _depth(98, 99, 1000),  # before the snapshot, dropped
    _depth(100, 101, 1100, b=[["10.0", "3"]]),  # bridging event
    _trade(0.5, False),  # aggressive buy
    _trade(0.2, True),  # aggressive sell
    _depth(102, 102, 1200, a=[["10.1", "4"]]),
    _depth(103, 104, 1300),
]


class FakeWS:
    def __init__(self, msgs):
        self.msgs = msgs

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for m in self.msgs:
            await asyncio.sleep(0.01)  # let the snapshot thread finish
            yield m
        await asyncio.sleep(3600)


def test_stream_rows_sync_and_trade_flow(monkeypatch):
    fake = types.ModuleType("websockets")
    fake.connect = lambda *a, **k: FakeWS(MESSAGES)
    monkeypatch.setitem(sys.modules, "websockets", fake)
    monkeypatch.setattr(stream, "_fetch_snapshot", lambda url: {
        "lastUpdateId": 100, "bids": [["10.0", "1"], ["9.9", "1"]], "asks": [["10.1", "1"], ["10.2", "1"]],
    })

    # Run the "REST call" inline instead of in a worker thread, so the test does not
    # depend on how fast the OS starts threads (slow on Windows -> flaky timeout).
    async def inline_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(stream.asyncio, "to_thread", inline_to_thread)

    async def collect():
        rows = []
        async for r in stream.stream_rows(VENUES["binanceus"], "BTCUSDT", depth=2):
            rows.append(r)
            if len(rows) == 2:
                return rows

    rows = asyncio.run(asyncio.wait_for(collect(), 5))
    # first row after sync: bridging event was applied during sync; next update arrives at E=1200
    assert rows[0]["ts"] == 1200 and rows[0]["bid_sz_1"] == 3.0 and rows[0]["ask_sz_1"] == 4.0
    assert rows[0]["buy_vol"] == 0.5 and rows[0]["sell_vol"] == 0.2 and rows[0]["n_trades"] == 2
    assert rows[1]["ts"] == 1300 and rows[1]["n_trades"] == 0
