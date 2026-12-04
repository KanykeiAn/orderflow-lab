"""Order-flow features and forward-return labels.

All features at row ``t`` use information available at or before ``t`` only.
Windows are wall-clock based (pandas time-rolling), so irregular update
spacing is handled correctly. The live engine calls exactly this function on a
rolling buffer, which guarantees train/live feature parity (tested).

References
----------
* Cont, Kukanov & Stoikov (2014), "The Price Impact of Order Book Events" -- OFI.
* Xu, Gould & Howison (2019), "Multi-Level Order-Flow Imbalance" -- MLOFI.
* Stoikov (2018), "The micro-price".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS_S: tuple[int, ...] = (1, 5, 30)
OFI_LEVELS = 5
NORM_WINDOW = "60s"
# Longest look-back any feature uses; the live buffer must exceed this.
MAX_LOOKBACK_S = 60


def mid_price(df: pd.DataFrame) -> pd.Series:
    return (df["bid_px_1"] + df["ask_px_1"]) / 2.0


def _level_ofi(df: pd.DataFrame, i: int) -> np.ndarray:
    """Cont et al. order-flow imbalance contribution of book level ``i``."""
    bp, bs = df[f"bid_px_{i}"].to_numpy(), df[f"bid_sz_{i}"].to_numpy()
    ap, as_ = df[f"ask_px_{i}"].to_numpy(), df[f"ask_sz_{i}"].to_numpy()
    bp0, bs0 = np.roll(bp, 1), np.roll(bs, 1)
    ap0, as0 = np.roll(ap, 1), np.roll(as_, 1)
    e = (
        np.where(bp >= bp0, bs, 0.0)
        - np.where(bp <= bp0, bs0, 0.0)
        - np.where(ap <= ap0, as_, 0.0)
        + np.where(ap >= ap0, as0, 0.0)
    )
    e[0] = 0.0
    return e


def _time_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.to_datetime(df["ts"].to_numpy(), unit="ms")


def value_at_offset(
    ts: np.ndarray, values: np.ndarray, offset_ms: float, max_gap_ms: float = 2000.0
) -> np.ndarray:
    """Value of ``values`` at time ``ts + offset``.

    Forward offsets take the first observation at or after the target time;
    backward offsets take the last observation at or before it. NaN if outside
    the sample or if the nearest observation is more than ``max_gap_ms`` away
    from the target (e.g. across a recording gap).
    """
    target = ts + offset_ms
    n = len(ts)
    if offset_ms >= 0:
        idx = np.searchsorted(ts, target, side="left")
        ok = idx < n
        safe = np.minimum(idx, n - 1)
        ok &= ts[safe] - target <= max_gap_ms
    else:
        idx = np.searchsorted(ts, target, side="right") - 1
        ok = idx >= 0
        safe = np.maximum(idx, 0)
        ok &= target - ts[safe] <= max_gap_ms
    out = np.full(n, np.nan)
    out[ok] = values[idx[ok]]
    return out


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.reset_index(drop=True)
    ts = df["ts"].to_numpy(dtype="int64")
    tidx = _time_index(df)
    mid = mid_price(df).to_numpy()
    out = pd.DataFrame(index=df.index)

    bs1, as1 = df["bid_sz_1"].to_numpy(), df["ask_sz_1"].to_numpy()
    out["spread_bps"] = (df["ask_px_1"] - df["bid_px_1"]).to_numpy() / mid * 1e4
    micro = (df["bid_px_1"].to_numpy() * as1 + df["ask_px_1"].to_numpy() * bs1) / (bs1 + as1)
    out["micro_dev_bps"] = (micro - mid) / mid * 1e4
    out["imb_l1"] = (bs1 - as1) / (bs1 + as1)
    levels = min(OFI_LEVELS, sum(1 for c in df.columns if c.startswith("bid_sz_")))
    bdep = sum(df[f"bid_sz_{i}"].to_numpy() for i in range(1, levels + 1))
    adep = sum(df[f"ask_sz_{i}"].to_numpy() for i in range(1, levels + 1))
    out[f"imb_l{levels}"] = (bdep - adep) / (bdep + adep)

    ofi1 = pd.Series(_level_ofi(df, 1), index=tidx)
    mlofi = pd.Series(sum(_level_ofi(df, i) for i in range(1, levels + 1)), index=tidx)
    depth_norm = pd.Series((bs1 + as1) / 2.0, index=tidx).rolling(NORM_WINDOW).mean().to_numpy()
    ml_norm = pd.Series((bdep + adep) / 2.0, index=tidx).rolling(NORM_WINDOW).mean().to_numpy()

    buy = pd.Series(df.get("buy_vol", pd.Series(0.0, index=df.index)).to_numpy(), index=tidx)
    sell = pd.Series(df.get("sell_vol", pd.Series(0.0, index=df.index)).to_numpy(), index=tidx)
    log_mid = np.log(mid)
    ret1 = pd.Series(np.diff(log_mid, prepend=log_mid[0]), index=tidx)

    for w in WINDOWS_S:
        win = f"{w}s"
        out[f"ofi_{w}s"] = ofi1.rolling(win).sum().to_numpy() / depth_norm
        out[f"mlofi_{w}s"] = mlofi.rolling(win).sum().to_numpy() / ml_norm
        b = buy.rolling(win).sum().to_numpy()
        s = sell.rolling(win).sum().to_numpy()
        tot = b + s
        out[f"tflow_{w}s"] = np.divide(b - s, tot, out=np.zeros_like(tot), where=tot > 0)
        past = value_at_offset(ts, log_mid, -w * 1000.0)
        out[f"ret_{w}s"] = (log_mid - past) * 1e4

    out["rv_30s"] = ret1.rolling("30s").std().to_numpy() * 1e4
    return out


def feature_columns(df_features: pd.DataFrame) -> list[str]:
    return list(df_features.columns)


def forward_returns(df: pd.DataFrame, horizons_s: tuple[float, ...]) -> pd.DataFrame:
    """Forward log mid-price return in bps for each horizon (seconds)."""
    ts = df["ts"].to_numpy(dtype="int64")
    log_mid = np.log(mid_price(df).to_numpy())
    out = pd.DataFrame(index=df.reset_index(drop=True).index)
    for h in horizons_s:
        fut = value_at_offset(ts, log_mid, h * 1000.0)
        out[f"fwd_{h:g}s"] = (fut - log_mid) * 1e4
    return out


def warmup_mask(df: pd.DataFrame) -> np.ndarray:
    """Rows with a full look-back window behind them."""
    ts = df["ts"].to_numpy(dtype="int64")
    return ts >= ts[0] + MAX_LOOKBACK_S * 1000
