"""Command line: python -m orderflow_lab {collect,research,fit,live,demo} ..."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .venues import get_venue


def _paths(data: str) -> list[Path]:
    p = Path(data)
    files = sorted(p.glob("*.csv*")) if p.is_dir() else [p]
    if not files:
        raise SystemExit(f"no .csv/.csv.gz files in {data}")
    return files


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="orderflow_lab", description=__doc__)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="record live L2 book + trades to data/")
    c.add_argument("--venue", default="binanceus")
    c.add_argument("--symbol", default="BTCUSDT")
    c.add_argument("--depth", type=int, default=10)
    c.add_argument("--minutes", type=float, default=None, help="stop after N minutes (default: run forever)")
    c.add_argument("--out", default="data")

    r = sub.add_parser("research", help="signal/decay/walk-forward/backtest report")
    r.add_argument("--data", default="data")
    r.add_argument("--horizons", type=float, nargs="+", default=[1, 2, 5, 10, 30, 60])
    r.add_argument("--fee-bps", type=float, default=10.0)
    r.add_argument("--latency-ms", type=float, default=100.0)
    r.add_argument("--folds", type=int, default=5)
    r.add_argument("--out", default="reports/latest")
    r.add_argument("--title", default="")

    f = sub.add_parser("fit", help="fit the deployable linear signal for one horizon")
    f.add_argument("--data", default="data")
    f.add_argument("--horizon", type=float, default=5.0)
    f.add_argument("--fee-bps", type=float, default=10.0)
    f.add_argument("--threshold-bps", type=float, default=None, help="default: 2*fee + median spread")
    f.add_argument("--out", default="models/signal.json")

    lv = sub.add_parser("live", help="real-time paper trading (or --replay recorded files)")
    lv.add_argument("--model", default="models/signal.json")
    lv.add_argument("--venue", default="binanceus")
    lv.add_argument("--symbol", default="BTCUSDT")
    lv.add_argument("--depth", type=int, default=10)
    lv.add_argument("--latency-ms", type=float, default=100.0)
    lv.add_argument("--replay", default=None, help="file or folder of recorded rows instead of the websocket")
    lv.add_argument("--speed", type=float, default=0.0, help="replay speed multiplier; 0 = as fast as possible")
    lv.add_argument("--log-dir", default="logs")

    d = sub.add_parser("demo", help="offline end-to-end run on SYNTHETIC data (no network)")
    d.add_argument("--signal", type=float, default=0.08, help="planted signal strength; 0 = null market")
    d.add_argument("--hours", type=float, default=2.0)
    d.add_argument("--seed", type=int, default=7)

    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    if a.cmd == "collect":
        from .collector import run

        run(get_venue(a.venue), a.symbol, Path(a.out), a.depth, a.minutes)

    elif a.cmd == "research":
        from .research import load_rows, run_research

        df = load_rows(_paths(a.data))
        res = run_research(df, Path(a.out), tuple(a.horizons), a.fee_bps, a.latency_ms, a.folds, a.title)
        print(res["model"].round(3).to_string(index=False))
        print(f"\nreport: {Path(a.out) / 'report.md'}")

    elif a.cmd == "fit":
        from .model import fit_signal
        from .research import load_rows

        sig = fit_signal(load_rows(_paths(a.data)), a.horizon, a.fee_bps, threshold_bps=a.threshold_bps)
        sig.save(Path(a.out))
        print(f"saved {a.out}: horizon {sig.horizon_s:g}s, threshold ±{sig.threshold_bps:.2f} bps, "
              f"{sig.trained_rows:,} training rows")

    elif a.cmd == "live":
        from .live import replay, run_live
        from .model import LinearSignal

        model = LinearSignal.load(Path(a.model))
        log_dir = Path(a.log_dir) if a.log_dir else None
        if a.replay:
            s = replay(model, _paths(a.replay), log_dir, a.speed, a.latency_ms)
            print(f"replay done: {len(s.broker.trades)} paper trades, net {s.broker.net_bps:+.2f} bps, "
                  f"live IC {s.ic.ic:+.3f}")
        else:
            run_live(model, get_venue(a.venue), a.symbol, log_dir, a.depth, a.latency_ms)

    elif a.cmd == "demo":
        from .demo import run_demo

        run_demo(a.signal, a.hours, a.seed)


if __name__ == "__main__":
    main()
