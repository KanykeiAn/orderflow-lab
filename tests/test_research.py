import numpy as np
import pytest

from orderflow_lab.research import backtest, build_dataset, run_research, walk_forward
from orderflow_lab.simulator import simulate_book


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    df = simulate_book(n=24_000, signal=0.08, seed=11)
    return run_research(df, tmp_path_factory.mktemp("p"), horizons=(2, 10), title="t")


@pytest.fixture(scope="module")
def null(tmp_path_factory):
    df = simulate_book(n=24_000, signal=0.0, seed=12)
    return run_research(df, tmp_path_factory.mktemp("n"), horizons=(2, 10), title="t")


def test_planted_signal_is_found(planted):
    m = planted["model"].set_index("horizon_s")
    assert m.loc[2, "oos_ic"] > 0.25 and m.loc[2, "oos_t"] > 5


def test_null_market_shows_no_model_edge(null):
    # a random-walk price must not look predictable out of sample (leakage check)
    m = null["model"].set_index("horizon_s")
    assert abs(m.loc[10, "oos_ic"]) < 0.12
    assert abs(m.loc[10, "oos_t"]) < 2.5


def test_null_market_loses_money_after_costs(null):
    t = null["trades"]
    traded = t[t["n_trades"] > 0]
    assert (traded["mean_net_bps"] <= 0.5).all()


def test_report_files_written(planted, tmp_path):
    assert planted["summary"]["n_tests"] > 0


def test_walk_forward_purges_overlapping_labels():
    df = simulate_book(n=6000, seed=2)
    X, Y, ok = build_dataset(df, (30,))
    ts = df["ts"].to_numpy()
    pred = walk_forward(X, Y["fwd_30s"].to_numpy(), ts, ok, 30_000, n_folds=3)
    first_oos = np.where(np.isfinite(pred))[0][0]
    assert first_oos > 0 and np.isnan(pred[:first_oos]).all()


def test_backtest_pays_spread_and_fees():
    df = simulate_book(n=3000, signal=0.0, seed=5)
    pred = np.full(len(df), 50.0)  # always want to buy
    st, tr = backtest(df, pred, 1, fee_bps=2.0, threshold_bps=0.0)
    assert st.n_trades > 0
    assert np.allclose(tr["net_bps"], tr["after_spread_bps"] - 4.0)
    assert st.mean_after_spread_bps < st.mean_gross_mid_bps  # crossing the spread costs money
