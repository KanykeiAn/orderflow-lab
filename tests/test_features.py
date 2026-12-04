import numpy as np
import pandas as pd

from orderflow_lab.features import compute_features, forward_returns, value_at_offset
from orderflow_lab.simulator import simulate_book


def test_features_do_not_look_ahead():
    df = simulate_book(n=1500, seed=3)
    k = 1000
    base = compute_features(df).iloc[: k + 1]
    tampered = df.astype(float).assign(ts=df["ts"])
    rng = np.random.default_rng(0)
    for c in tampered.columns:
        if c != "ts":
            tampered.loc[k + 1 :, c] = tampered.loc[k + 1 :, c] * rng.uniform(0.5, 1.5, len(df) - k - 1)
    after = compute_features(tampered).iloc[: k + 1]
    pd.testing.assert_frame_equal(base, after)


def test_forward_return_uses_future_mid():
    df = pd.DataFrame({
        "ts": [0, 1000, 2000, 3000],
        "bid_px_1": [99.0, 100.0, 101.0, 102.0],
        "ask_px_1": [101.0, 102.0, 103.0, 104.0],
    })
    y = forward_returns(df, (1,))["fwd_1s"].to_numpy()
    assert np.isclose(y[0], np.log(101 / 100) * 1e4)
    assert np.isnan(y[-1])


def test_value_at_offset_respects_gaps():
    ts = np.array([0, 100, 200, 10_000])
    v = np.arange(4.0)
    fwd = value_at_offset(ts, v, 1000, max_gap_ms=2000)
    assert np.isnan(fwd[0])  # next observation is 9 s late
    back = value_at_offset(ts, v, -150)
    assert back[2] == 0.0 and np.isnan(back[0])


def test_ofi_sign_on_bid_queue_growth():
    df = simulate_book(n=3, depth=5, seed=0)
    df.loc[1, df.columns.drop("ts")] = df.loc[0, df.columns.drop("ts")]
    df.loc[1, "bid_sz_1"] = df.loc[0, "bid_sz_1"] + 10  # only the best bid queue grows
    f = compute_features(df.iloc[:2])
    assert f["ofi_1s"].iloc[1] > 0
