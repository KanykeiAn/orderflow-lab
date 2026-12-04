"""The live engine must reproduce research exactly: same features, same predictions, same trades."""

import numpy as np

from orderflow_lab.features import compute_features, warmup_mask
from orderflow_lab.live import Session
from orderflow_lab.model import fit_signal
from orderflow_lab.research import backtest
from orderflow_lab.simulator import simulate_book


def test_live_matches_batch_predictions_and_trades():
    train = simulate_book(n=8000, signal=0.08, seed=21)
    test = simulate_book(n=2400, signal=0.08, seed=22, start_ts=1_800_000_000_000)
    sig = fit_signal(train, horizon_s=2, fee_bps=0.0, threshold_bps=1.0)

    s = Session(sig, out_dir=None, latency_ms=100, quiet=True, record_ticks=True)
    for row in test.to_dict("records"):
        s.on_row(row)
    live_pred = np.array([np.nan if t.pred_bps is None else t.pred_bps for t in s.ticks])

    batch_pred = sig.predict(compute_features(test))
    batch_pred[~warmup_mask(test)] = np.nan

    np.testing.assert_allclose(live_pred, batch_pred, rtol=1e-9, atol=1e-9, equal_nan=True)

    st, tr = backtest(test, batch_pred, 2, fee_bps=0.0, threshold_bps=1.0, latency_ms=100)
    live_trades = s.broker.trades
    assert st.n_trades == len(live_trades) > 10
    np.testing.assert_allclose(tr["net_bps"].to_numpy(), [t["net_bps"] for t in live_trades])
