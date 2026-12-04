"""Offline end-to-end demo on synthetic data: research -> fit -> live replay.

Runs without network access so the whole pipeline can be checked anywhere
(and in CI). Results are about a simulated market and mean nothing for BTC.
"""

from __future__ import annotations

from pathlib import Path

from .live import replay
from .model import fit_signal
from .research import run_research
from .simulator import simulate_book


def run_demo(signal: float = 0.08, hours: float = 2.0, seed: int = 7, root: Path = Path(".")) -> dict:
    n = int(hours * 3600 * 10)
    df = simulate_book(n=n, signal=signal, seed=seed)
    tag = f"synthetic_s{signal:g}"
    data_dir = root / "data" / tag
    data_dir.mkdir(parents=True, exist_ok=True)
    split = int(len(df) * 0.7)
    df.iloc[:split].to_csv(data_dir / "train.csv.gz", index=False)
    df.iloc[split:].to_csv(data_dir / "test.csv.gz", index=False)

    print(f"[1/3] research on {len(df):,} synthetic rows (signal={signal})")
    res = run_research(df, root / "reports" / tag, horizons=(1, 2, 5, 10, 30), fee_bps=1.0,
                       title=f"(SYNTHETIC, signal={signal:g})")
    print(res["model"].round(3).to_string(index=False))

    print("[2/3] fit 5s signal on the first 70% (fee 1 bp/side, a cheap fee tier; still crossing the spread)")
    sig = fit_signal(df.iloc[:split].reset_index(drop=True), horizon_s=5, fee_bps=1.0)
    model_path = root / "models" / f"{tag}.json"
    sig.save(model_path)

    print("[3/3] replay the unseen 30% through the live engine + paper broker")
    s = replay(sig, [data_dir / "test.csv.gz"], root / "logs" / tag, quiet=True)
    out = {"trades": len(s.broker.trades), "net_bps": s.broker.net_bps, "live_ic": s.ic.ic}
    print(f"paper trades: {out['trades']}, net {out['net_bps']:+.2f} bps, live IC {out['live_ic']:+.3f}")
    print(f"report: {root / 'reports' / tag / 'report.md'}")
    return out
