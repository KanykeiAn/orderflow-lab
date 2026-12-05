# orderflow-lab

[![tests](https://github.com/KanykeiAn/orderflow-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/KanykeiAn/orderflow-lab/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Real-time order-flow research on crypto limit order books: from raw websocket data to a live paper-trading signal, with the statistics to tell a real edge from noise.**

> Research question: *How much short-horizon predictability does order-flow imbalance carry for the mid-price of a liquid crypto pair, how fast does it decay, and does any of it survive spread, fees and latency for a taker?*

This is a research project, not a money printer. It never sends orders: the "live" mode is a paper broker. Nothing here is financial advice.

## What it does

```
Binance websocket (depth@100ms + aggTrade)
        │  snapshot + diff synchronisation, gap detection, auto-resync
        ▼
 local L2 book ──► recorder (hourly .csv.gz)  ──► research: IC, decay, walk-forward, cost-aware backtest
        │                                                   │
        └──────────► live engine (same feature code) ◄── fitted model (JSON)
                          │
                          ▼
                    paper broker + live IC monitor
```

| Stage | Details |
|---|---|
| **Book sync** | Implements Binance's documented snapshot + diff protocol as a pure, unit-tested state machine; detects sequence gaps and resynchronises. |
| **Features** | Order-flow imbalance (Cont, Kukanov & Stoikov 2014), multi-level OFI (Xu, Gould & Howison 2019), micro-price deviation (Stoikov 2018), L1/L5 depth imbalance, aggressive trade flow, past returns, realised volatility. Wall-clock windows of 1s / 5s / 30s. |
| **Labels** | Forward log mid-price returns at 1–60s, with gap-aware lookups (no labels across recording gaps). |
| **Signal statistics** | Spearman IC on **non-overlapping** samples (overlapping labels inflate t-stats), **Bonferroni** correction across every (feature × horizon) test. |
| **Model** | Ridge regression, expanding walk-forward with **purging**: training rows whose label window reaches into the test fold are removed. |
| **Backtest** | Taker execution: decide at *t*, fill at the touch after a latency, exit at the touch after the horizon, pay fees both ways. Threshold = round-trip cost, fixed in advance (not tuned). Reports gross mid-to-mid edge, edge after spread, net PnL with block-bootstrap CI, and the **break-even fee**. Swept over fee tiers. |
| **Live** | Rolling-buffer engine that calls the exact research feature code, so live predictions equal batch predictions (enforced by a test). Paper broker mirrors backtest execution. Prints a live IC of forecasts vs realised moves. |

## Quick start

```bash
pip install -r requirements.txt

# 0. Offline sanity run on synthetic data (no network needed)
python -m orderflow_lab demo

# 1. Record data (from the US use binanceus; binance.com blocks US IPs)
python -m orderflow_lab collect --venue binanceus --symbol BTCUSDT --minutes 120

# 2. Research report -> reports/latest/report.md + ic_decay.png
python -m orderflow_lab research --data data --fee-bps 10 --title "BTCUSDT"

# 3. Fit a deployable signal for one horizon
python -m orderflow_lab fit --data data --horizon 5 --fee-bps 10

# 4. Real-time paper trading (or replay a recording with --replay data)
python -m orderflow_lab live --venue binanceus --symbol BTCUSDT
```

Live output, one line per second:

```
14:02:11 mid=97,412.35 spr= 0.01bp pred= +0.84bp thr=±20.0 pos=flat    trades=   0 net=   +0.00bp liveIC=+0.214
```

## Results on real data

*To be filled after recording. Plan: ≥ 1 week of BTCUSDT and ETHUSDT, report the decay curve, OOS IC per horizon, and the break-even fee, split by time of day and volatility regime.*

## Pipeline validation (synthetic markets)

Before trusting any number on real data, the pipeline is checked on two simulated markets (`orderflow_lab/simulator.py`):

* **planted**: a persistent latent order flow tilts the book *and* pushes the price, so imbalance truly predicts returns;
* **null**: the same imbalanced-looking book, but prices are a pure random walk.

| | planted | null |
|---|---|---|
| Walk-forward OOS IC, 2s | 0.48 (t ≈ 30) | 0.01 (t ≈ 0.4) |
| Walk-forward OOS IC, 10s | 0.26 (t ≈ 6.6) | 0.02 (t ≈ 0.5) |

<img src="docs/validation_planted.png" width="49%"> <img src="docs/validation_null.png" width="49%">

The pipeline recovers the planted signal and its decay, and finds no model edge in the null market, a basic leakage check. Two things the null market makes visible:

* a short-horizon **bid-ask bounce** shows up as negative IC for 1s features even without any real signal; it is not tradable for a taker;
* even with a strong planted signal, a taker at 10 bps/side almost never trades, because forecasts rarely exceed the round-trip cost. The break-even fee column quantifies how cheap execution would need to be.

These are properties of the simulator, not of any real market.

## Tests

```bash
pytest -q
```

* book synchronisation: stale events, bridging event, too-old snapshot, sequence gap → resync
* websocket transport against a fake exchange feed
* features never look ahead (future rows are scrambled, past features must not change)
* planted signal found; null market shows no OOS edge and no positive net PnL
* purging in walk-forward; backtest charges spread and fees
* **train/live parity**: live engine predictions and paper trades equal the batch research path exactly

## Layout

```
orderflow_lab/
  book.py        local book + Binance sync state machine
  stream.py      websocket transport -> consistent book rows
  collector.py   recorder
  features.py    OFI, MLOFI, micro-price, imbalance, trade flow, labels
  research.py    IC tables, walk-forward, backtest, report
  model.py       deployable linear signal (JSON, no pickle)
  live.py        live engine, paper broker, live IC tracker, replay
  simulator.py   synthetic LOB for validation
  demo.py        offline end-to-end run
tests/
```

## Limitations and next steps

* Taker-only execution model; a maker strategy needs queue-position modelling and adverse-selection accounting.
* 100 ms depth stream, not full tick-by-tick order events.
* Linear model by design (interpretable, hard to overfit); nonlinear models are a next step only if the linear baseline shows stable OOS IC.
* Next: regime splits (volatility, time of day), cross-asset lead-lag (BTC → ETH), and a maker simulation.

## License

MIT
