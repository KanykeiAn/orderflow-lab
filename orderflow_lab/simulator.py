"""Synthetic limit-order-book generator for tests and offline demos.

A latent, persistent order-flow process ``f`` tilts queue sizes and trade
aggression. With ``signal > 0`` it also pushes the fair value, so imbalance
features genuinely predict future mid moves. With ``signal = 0`` the book
looks just as "imbalanced" but prices are a pure random walk: any edge the
pipeline finds there is leakage or overfitting. Both cases are tested.

This is NOT market data; never report results from it as findings.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from .book import row_columns


def simulate_book(
    n: int = 60_000, depth: int = 10, dt_ms: int = 100, signal: float = 0.08,
    persistence_s: float = 3.0, price: float = 100.0, tick: float = 0.01,
    vol_ticks: float = 0.35, seed: int = 0, start_ts: int = 1_765_000_000_000,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    phi = np.exp(-dt_ms / 1000 / persistence_s)
    shocks = rng.standard_normal(n) * np.sqrt(1 - phi**2)
    f = lfilter([1.0], [1.0, -phi], shocks)  # AR(1), unit variance

    steps = signal * f * tick + vol_ticks * tick * rng.standard_normal(n)
    fair = price + np.cumsum(steps)

    wide = rng.random(n) < 0.15
    bid1 = np.floor(fair / tick - 0.5 - wide * 0.5) * tick
    ask1 = bid1 + tick * (1 + wide)

    base = 5.0
    cols: dict[str, np.ndarray] = {"ts": start_ts + np.arange(n, dtype=np.int64) * dt_ms}
    for i in range(1, depth + 1):
        tilt = 0.6 / i
        cols[f"bid_px_{i}"] = np.round(bid1 - (i - 1) * tick, 8)
        cols[f"ask_px_{i}"] = np.round(ask1 + (i - 1) * tick, 8)
        cols[f"bid_sz_{i}"] = np.round(base * i**0.5 * np.exp(tilt * f + 0.4 * rng.standard_normal(n)), 4)
        cols[f"ask_sz_{i}"] = np.round(base * i**0.5 * np.exp(-tilt * f + 0.4 * rng.standard_normal(n)), 4)
    lam = 0.8
    nb = rng.poisson(lam * np.exp(0.7 * f))
    ns = rng.poisson(lam * np.exp(-0.7 * f))
    cols["buy_vol"] = np.round(nb * rng.exponential(0.3, n), 4)
    cols["sell_vol"] = np.round(ns * rng.exponential(0.3, n), 4)
    cols["n_trades"] = nb + ns
    return pd.DataFrame(cols)[row_columns(depth)]
