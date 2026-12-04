"""Real-time signal engine and paper broker.

The engine keeps a rolling buffer of book rows and recomputes features with
the *same* ``compute_features`` used in research, so live predictions match
the backtest exactly (see tests/test_parity.py). The paper broker mirrors the
backtest's execution rules: decide at t, fill at the touch after latency, exit
at the touch after the horizon, pay the fee on both sides.

Paper trading only. Nothing here sends orders to an exchange.
"""

from __future__ import annotations

import asyncio
import csv
import gzip
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

from .features import MAX_LOOKBACK_S, compute_features
from .model import LinearSignal

log = logging.getLogger(__name__)


@dataclass
class Tick:
    ts: int
    bid: float
    ask: float
    pred_bps: float | None

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2


class LiveEngine:
    def __init__(self, model: LinearSignal) -> None:
        self.model = model
        self.keep_ms = (MAX_LOOKBACK_S + 5) * 1000
        self.rows: deque[dict] = deque()
        self.first_ts: int | None = None

    def on_row(self, row: dict) -> Tick:
        ts = int(row["ts"])
        if self.first_ts is None:
            self.first_ts = ts
        self.rows.append(row)
        while self.rows and self.rows[0]["ts"] < ts - self.keep_ms:
            self.rows.popleft()
        pred = None
        if ts >= self.first_ts + MAX_LOOKBACK_S * 1000:
            feats = compute_features(pd.DataFrame(list(self.rows))).iloc[-1]
            if np.isfinite(feats[self.model.features].to_numpy(dtype=float)).all():
                pred = self.model.predict_row(feats)
        return Tick(ts, float(row["bid_px_1"]), float(row["ask_px_1"]), pred)


@dataclass
class PaperBroker:
    horizon_s: float
    threshold_bps: float
    fee_bps: float
    latency_ms: float = 100.0
    pending: dict | None = None
    position: dict | None = None
    trades: list[dict] = field(default_factory=list)

    def on_tick(self, t: Tick) -> dict | None:
        """Advance one tick. Returns a closed trade, if any."""
        closed = None
        if self.position and t.ts >= self.position["exit_due"]:
            p = self.position
            if p["side"] > 0:
                after_spread = (t.bid / p["entry_px"] - 1) * 1e4
            else:
                after_spread = (p["entry_px"] / t.ask - 1) * 1e4
            closed = {
                "signal_ts": p["signal_ts"], "entry_ts": p["entry_ts"], "exit_ts": t.ts,
                "side": p["side"], "pred_bps": p["pred"],
                "gross_mid_bps": p["side"] * (t.mid / p["signal_mid"] - 1) * 1e4,
                "after_spread_bps": after_spread, "net_bps": after_spread - 2 * self.fee_bps,
            }
            self.trades.append(closed)
            self.position = None
        if self.pending and t.ts >= self.pending["fill_due"]:
            p = self.pending
            self.position = {
                **p, "entry_ts": t.ts, "entry_px": t.ask if p["side"] > 0 else t.bid,
                "exit_due": t.ts + self.horizon_s * 1000,
            }
            self.pending = None
        if (
            self.position is None and self.pending is None and t.pred_bps is not None
            and abs(t.pred_bps) > self.threshold_bps
        ):
            self.pending = {
                "signal_ts": t.ts, "side": 1 if t.pred_bps > 0 else -1, "pred": t.pred_bps,
                "signal_mid": t.mid, "fill_due": t.ts + self.latency_ms,
            }
        return closed

    @property
    def net_bps(self) -> float:
        return float(sum(tr["net_bps"] for tr in self.trades))


class LiveICTracker:
    """Rolling Spearman IC between live forecasts and what actually happened."""

    def __init__(self, horizon_s: float, window: int = 300) -> None:
        self.h_ms = horizon_s * 1000
        self.open: deque[tuple[int, float, float]] = deque()
        self.pairs: deque[tuple[float, float]] = deque(maxlen=window)
        self.next_sample = -np.inf

    def on_tick(self, t: Tick) -> None:
        while self.open and t.ts >= self.open[0][0] + self.h_ms:
            ts0, pred, mid0 = self.open.popleft()
            self.pairs.append((pred, (t.mid / mid0 - 1) * 1e4))
        if t.pred_bps is not None and t.ts >= self.next_sample:  # non-overlapping samples
            self.open.append((t.ts, t.pred_bps, t.mid))
            self.next_sample = t.ts + self.h_ms

    @property
    def ic(self) -> float:
        if len(self.pairs) < 20:
            return float("nan")
        p, r = np.array(self.pairs).T
        if p.std() == 0 or r.std() == 0:
            return float("nan")
        return float(stats.spearmanr(p, r).statistic)


class Session:
    """Engine + broker + IC tracker + logging, independent of the data source."""

    def __init__(self, model: LinearSignal, out_dir: Path | None = None, latency_ms: float = 100.0,
                 fee_bps: float | None = None, quiet: bool = False, record_ticks: bool = False) -> None:
        fee = model.fee_bps if fee_bps is None else fee_bps
        self.engine = LiveEngine(model)
        self.broker = PaperBroker(model.horizon_s, model.threshold_bps, fee, latency_ms)
        self.ic = LiveICTracker(model.horizon_s)
        self.quiet = quiet
        self.record_ticks = record_ticks
        self.last_print = 0
        self.n = 0
        self.ticks: list[Tick] = []
        self._fh = self._writer = None
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            self._fh = open(out_dir / f"paper_trades_{int(time.time())}.csv", "w", newline="")

    def on_row(self, row: dict) -> Tick:
        t = self.engine.on_row(row)
        if self.record_ticks:
            self.ticks.append(t)
        self.ic.on_tick(t)
        closed = self.broker.on_tick(t)
        self.n += 1
        if closed and self._fh:
            if self._writer is None:
                self._writer = csv.DictWriter(self._fh, fieldnames=list(closed))
                self._writer.writeheader()
            self._writer.writerow(closed)
            self._fh.flush()
        if not self.quiet and t.ts - self.last_print >= 1000:
            self.last_print = t.ts
            self._print(t)
        return t

    def _print(self, t: Tick) -> None:
        b = self.broker
        pos = "flat"
        if b.position:
            pos = "LONG " if b.position["side"] > 0 else "SHORT"
        elif b.pending:
            pos = "pending"
        pred = f"{t.pred_bps:+6.2f}" if t.pred_bps is not None else " warm-up"
        print(
            f"{time.strftime('%H:%M:%S', time.gmtime(t.ts / 1000))} mid={t.mid:,.2f} "
            f"spr={(t.ask - t.bid) / t.mid * 1e4:5.2f}bp pred={pred}bp thr=±{b.threshold_bps:.1f} "
            f"pos={pos:7s} trades={len(b.trades):4d} net={b.net_bps:+8.2f}bp liveIC={self.ic.ic:+.3f}",
            flush=True,
        )

    def close(self) -> None:
        if self._fh:
            self._fh.close()


def iter_csv_rows(paths: Iterable[Path]) -> Iterable[dict]:
    for p in sorted(paths):
        opener = gzip.open if str(p).endswith(".gz") else open
        with opener(p, "rt", newline="") as fh:
            for r in csv.DictReader(fh):
                yield {k: (int(v) if k in ("ts", "n_trades") else float(v)) for k, v in r.items()}


def replay(model: LinearSignal, paths: list[Path], out_dir: Path | None, speed: float = 0.0,
           latency_ms: float = 100.0, quiet: bool = False) -> Session:
    s = Session(model, out_dir, latency_ms, quiet=quiet)
    prev = None
    try:
        for row in iter_csv_rows(paths):
            if speed > 0 and prev is not None:
                time.sleep(max(0.0, (row["ts"] - prev) / 1000 / speed))
            prev = row["ts"]
            s.on_row(row)
    finally:
        s.close()
    return s


def run_live(model: LinearSignal, venue, symbol: str, out_dir: Path | None, depth: int = 10,
             latency_ms: float = 100.0) -> None:
    from .stream import stream_rows

    async def _main() -> None:
        s = Session(model, out_dir, latency_ms)
        print(f"paper trading {symbol} on {venue.name}: horizon {model.horizon_s:g}s, "
              f"threshold ±{model.threshold_bps:.2f} bps, fee {s.broker.fee_bps} bps/side. "
              f"Warm-up {MAX_LOOKBACK_S}s. Ctrl+C to stop.")
        try:
            async for row in stream_rows(venue, symbol, depth):
                s.on_row(row)
        finally:
            s.close()
            print(f"\nstopped: {len(s.broker.trades)} paper trades, net {s.broker.net_bps:+.2f} bps")

    try:
        asyncio.run(_main())
    except KeyboardInterrupt:
        pass
