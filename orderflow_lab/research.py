"""Research pipeline: signal quality, decay, walk-forward model and cost-aware backtest.

Research question
-----------------
How much short-horizon predictability does order-flow imbalance carry for the
mid-price of a liquid crypto pair, how fast does it decay with horizon, and
does any of it survive spread, fees and latency for a taker?

Guards against fooling ourselves
--------------------------------
* features are strictly backward-looking; labels strictly forward;
* IC t-stats use non-overlapping samples (overlapping labels inflate t);
* every (feature, horizon) pair is a separate test -> Bonferroni correction;
* walk-forward model with purging: a training row is dropped if its label
  window reaches into the test fold;
* the trading threshold is set from costs, not tuned on results;
* entries pay latency and cross the spread, exits cross it again.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import compute_features, forward_returns, value_at_offset, warmup_mask

DEFAULT_HORIZONS: tuple[float, ...] = (1, 2, 5, 10, 30, 60)


# --------------------------------------------------------------------------- data
def load_rows(paths: list[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted(paths)]
    if not frames:
        raise SystemExit("no data files found")
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    return df


def build_dataset(df: pd.DataFrame, horizons: tuple[float, ...]):
    X = compute_features(df)
    Y = forward_returns(df, horizons)
    ok = warmup_mask(df) & np.isfinite(X.to_numpy()).all(axis=1)
    return X, Y, ok


# ------------------------------------------------------------------- statistics
def _nonoverlap_idx(ts: np.ndarray, step_ms: float) -> np.ndarray:
    """Indices spaced at least ``step_ms`` apart."""
    keep, nxt = [], -np.inf
    for i, t in enumerate(ts):
        if t >= nxt:
            keep.append(i)
            nxt = t + step_ms
    return np.asarray(keep, dtype=int)


def spearman_ic(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < 30 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
        return np.nan, np.nan, n
    ic = stats.spearmanr(x[m], y[m]).statistic
    t = ic * np.sqrt((n - 2) / max(1e-12, 1 - ic**2))
    return float(ic), float(t), n


def ic_table(X: pd.DataFrame, Y: pd.DataFrame, ts: np.ndarray, ok: np.ndarray) -> pd.DataFrame:
    rows = []
    for hcol in Y.columns:
        h_ms = float(hcol[4:-1]) * 1000
        sub = np.where(ok)[0]
        sub = sub[_nonoverlap_idx(ts[sub], h_ms)]
        for f in X.columns:
            ic, t, n = spearman_ic(X[f].to_numpy()[sub], Y[hcol].to_numpy()[sub])
            rows.append({"feature": f, "horizon": hcol, "ic": ic, "t": t, "n": n})
    tab = pd.DataFrame(rows)
    n_tests = len(tab)
    tab["p"] = 2 * stats.norm.sf(np.abs(tab["t"]))
    tab["p_bonf"] = np.minimum(1.0, tab["p"] * n_tests)
    tab["significant"] = tab["p_bonf"] < 0.05
    return tab


def block_bootstrap_ci(x: np.ndarray, block: int = 10, n_boot: int = 2000, seed: int = 0):
    x = np.asarray(x, dtype=float)
    if len(x) < 2 * block:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(len(x) / block))
    starts = rng.integers(0, len(x) - block + 1, size=(n_boot, n_blocks))
    means = np.array([np.concatenate([x[s : s + block] for s in row])[: len(x)].mean() for row in starts])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---------------------------------------------------------------------- model
def make_model(alpha: float = 10.0):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def walk_forward(
    X: pd.DataFrame, y: np.ndarray, ts: np.ndarray, ok: np.ndarray, horizon_ms: float,
    n_folds: int = 5, alpha: float = 10.0,
) -> np.ndarray:
    """Expanding-window walk-forward with label purging. Returns OOS predictions (NaN in-sample)."""
    valid = ok & np.isfinite(y)
    idx = np.where(valid)[0]
    pred = np.full(len(y), np.nan)
    bounds = np.linspace(0, len(idx), n_folds + 2, dtype=int)  # first block is training-only
    Xv = X.to_numpy()
    for k in range(1, n_folds + 1):
        test = idx[bounds[k] : bounds[k + 1]]
        if len(test) == 0:
            continue
        test_start = ts[test[0]]
        train = idx[: bounds[k]]
        train = train[ts[train] + horizon_ms < test_start]  # purge
        if len(train) < 200:
            continue
        m = make_model(alpha).fit(Xv[train], y[train])
        pred[test] = m.predict(Xv[test])
    return pred


# ------------------------------------------------------------------ backtest
@dataclass
class TradeStats:
    horizon_s: float
    threshold_bps: float
    fee_bps: float
    latency_ms: float
    n_trades: int
    hit_rate: float
    mean_gross_mid_bps: float  # signal quality: mid-to-mid, no costs
    mean_after_spread_bps: float  # crossing the spread, before fees
    mean_net_bps: float  # after spread and fees
    net_t: float
    net_ci_low: float
    net_ci_high: float
    breakeven_fee_bps: float  # per-side fee at which net PnL would be zero
    total_net_bps: float


def backtest(
    df: pd.DataFrame, pred: np.ndarray, horizon_s: float, fee_bps: float,
    threshold_bps: float | None = None, latency_ms: float = 100.0,
) -> tuple[TradeStats, pd.DataFrame]:
    """Non-overlapping taker trades: enter after latency at the touch, exit at the touch after the horizon."""
    ts = df["ts"].to_numpy(dtype="int64")
    bid, ask = df["bid_px_1"].to_numpy(), df["ask_px_1"].to_numpy()
    mid = (bid + ask) / 2
    spread_bps = np.nanmedian((ask - bid) / mid * 1e4)
    if threshold_bps is None:
        threshold_bps = 2 * fee_bps + spread_bps  # round-trip cost: trade only if forecast beats it
    h_ms = horizon_s * 1000
    idx_arr = np.arange(len(ts), dtype=float)
    entry_i = value_at_offset(ts, idx_arr, latency_ms)
    trades, busy_until = [], -np.inf
    for i in np.where(np.isfinite(pred) & (np.abs(pred) > threshold_bps))[0]:
        if ts[i] < busy_until or not np.isfinite(entry_i[i]):
            continue
        e = int(entry_i[i])
        x = np.searchsorted(ts, ts[e] + h_ms, side="left")
        if x >= len(ts) or ts[x] - (ts[e] + h_ms) > 2000:
            continue
        side = 1 if pred[i] > 0 else -1
        if side > 0:
            after_spread = (bid[x] / ask[e] - 1) * 1e4
        else:
            after_spread = (bid[e] / ask[x] - 1) * 1e4
        gross_mid = side * (mid[x] / mid[i] - 1) * 1e4
        trades.append((ts[i], side, pred[i], gross_mid, after_spread, after_spread - 2 * fee_bps))
        busy_until = ts[x]
    tr = pd.DataFrame(trades, columns=["ts", "side", "pred_bps", "gross_mid_bps", "after_spread_bps", "net_bps"])
    n = len(tr)
    if n:
        net = tr["net_bps"].to_numpy()
        sd = net.std(ddof=1) if n > 1 else np.nan
        t = net.mean() / (sd / np.sqrt(n)) if n > 1 and sd > 0 else np.nan
        lo, hi = block_bootstrap_ci(net)
        st = TradeStats(
            horizon_s, float(threshold_bps), fee_bps, latency_ms, n,
            float((net > 0).mean()), float(tr["gross_mid_bps"].mean()),
            float(tr["after_spread_bps"].mean()), float(net.mean()), float(t), lo, hi,
            float(tr["after_spread_bps"].mean() / 2), float(net.sum()),
        )
    else:
        st = TradeStats(horizon_s, float(threshold_bps), fee_bps, latency_ms, 0, *([np.nan] * 9))
    return st, tr


# -------------------------------------------------------------------- runner
def run_research(
    df: pd.DataFrame, out_dir: Path, horizons: tuple[float, ...] = DEFAULT_HORIZONS,
    fee_bps: float = 10.0, latency_ms: float = 100.0, n_folds: int = 5, title: str = "",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    X, Y, ok = build_dataset(df, horizons)
    ts = df["ts"].to_numpy(dtype="int64")

    ics = ic_table(X, Y, ts, ok)
    ics.to_csv(out_dir / "feature_ic.csv", index=False)

    model_rows, trade_rows = [], []
    for h in horizons:
        col = f"fwd_{h:g}s"
        y = Y[col].to_numpy()
        pred = walk_forward(X, y, ts, ok, h * 1000, n_folds=n_folds)
        sub = np.where(np.isfinite(pred) & np.isfinite(y))[0]
        sub = sub[_nonoverlap_idx(ts[sub], h * 1000)]
        ic, t, n = spearman_ic(pred[sub], y[sub])
        hit = float((np.sign(pred[sub]) == np.sign(y[sub]))[y[sub] != 0].mean()) if len(sub) else np.nan
        model_rows.append({"horizon_s": h, "oos_ic": ic, "oos_t": t, "n_nonoverlap": n, "dir_hit_rate": hit})
        # cost sweep: the assumed fee plus cheaper tiers (VIP / maker-like), each with its own fixed threshold
        for fee in sorted({0.0, 1.0, 2.5, fee_bps}):
            st, _ = backtest(df, pred, h, fee, latency_ms=latency_ms)
            trade_rows.append(asdict(st))
    model_tab = pd.DataFrame(model_rows)
    trade_tab = pd.DataFrame(trade_rows)
    model_tab.to_csv(out_dir / "model_oos.csv", index=False)
    trade_tab.to_csv(out_dir / "backtest.csv", index=False)

    _plot_decay(ics, model_tab, out_dir / "ic_decay.png", title)
    summary = {
        "title": title,
        "rows": int(len(df)),
        "hours": float((ts[-1] - ts[0]) / 3.6e6),
        "median_spread_bps": float(np.nanmedian(X["spread_bps"])),
        "fee_bps": fee_bps,
        "latency_ms": latency_ms,
        "n_tests": int(len(ics)),
        "n_significant_bonferroni": int(ics["significant"].sum()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    _write_report(out_dir, summary, ics, model_tab, trade_tab)
    return {"summary": summary, "ic": ics, "model": model_tab, "trades": trade_tab}


def _plot_decay(ics: pd.DataFrame, model_tab: pd.DataFrame, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hs = model_tab["horizon_s"].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 4))
    top = (
        ics.assign(absic=ics["ic"].abs()).groupby("feature")["absic"].max().sort_values(ascending=False).index[:4]
    )
    for f in top:
        s = ics[ics.feature == f]
        ax.plot(hs, s["ic"].to_numpy(), marker="o", lw=1.2, alpha=0.8, label=f)
    ax.plot(hs, model_tab["oos_ic"], marker="s", lw=2.5, color="black", label="ridge (walk-forward OOS)")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(hs)
    ax.set_xticklabels([f"{h:g}s" for h in hs])
    ax.set_xlabel("forecast horizon")
    ax.set_ylabel("Spearman IC (non-overlapping)")
    ax.set_title(f"Signal decay {title}".strip())
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _write_report(out_dir: Path, summary: dict, ics, model_tab, trade_tab) -> None:
    top = ics.assign(absic=ics["ic"].abs()).sort_values("absic", ascending=False).head(10)
    top = top[["feature", "horizon", "ic", "t", "n", "p_bonf"]]
    tt = trade_tab[[
        "horizon_s", "fee_bps", "threshold_bps", "n_trades", "mean_gross_mid_bps", "mean_after_spread_bps",
        "mean_net_bps", "net_ci_low", "net_ci_high", "breakeven_fee_bps",
    ]]
    text = f"""# Order-flow research report {summary['title']}

* rows: {summary['rows']:,} over {summary['hours']:.2f} h
* median spread: {summary['median_spread_bps']:.3f} bps; taker fee assumed {summary['fee_bps']} bps/side; latency {summary['latency_ms']:.0f} ms
* (feature, horizon) tests: {summary['n_tests']}; significant after Bonferroni: {summary['n_significant_bonferroni']}

![decay](ic_decay.png)

## Strongest single features (non-overlapping IC)
{_md_table(top)}

## Walk-forward ridge model (out-of-sample)
{_md_table(model_tab)}

## Taker backtest on OOS predictions, swept over fee levels
Threshold = round-trip cost (2 x fee + median spread), fixed in advance, not tuned.
The assumed fee is {summary['fee_bps']} bps/side; lower rows show what cheaper fee tiers would change.
`breakeven_fee_bps` is the per-side fee at which the strategy would have broken even.

{_md_table(tt)}
"""
    (out_dir / "report.md").write_text(text)
