"""Fit a deployable linear model and save it as plain JSON (no pickle)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .research import build_dataset, make_model


@dataclass
class LinearSignal:
    features: list[str]
    mean: list[float]
    scale: list[float]
    coef: list[float]
    intercept: float
    horizon_s: float
    threshold_bps: float
    fee_bps: float
    trained_rows: int
    trained_from_ts: int
    trained_to_ts: int

    def predict_row(self, x: dict | pd.Series) -> float:
        v = np.array([float(x[f]) for f in self.features])
        z = (v - np.asarray(self.mean)) / np.asarray(self.scale)
        return float(z @ np.asarray(self.coef) + self.intercept)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        z = (X[self.features].to_numpy() - np.asarray(self.mean)) / np.asarray(self.scale)
        return z @ np.asarray(self.coef) + self.intercept

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> "LinearSignal":
        return cls(**json.loads(Path(path).read_text()))


def fit_signal(
    df: pd.DataFrame, horizon_s: float, fee_bps: float, alpha: float = 10.0,
    threshold_bps: float | None = None,
) -> LinearSignal:
    X, Y, ok = build_dataset(df, (horizon_s,))
    y = Y.iloc[:, 0].to_numpy()
    m = ok & np.isfinite(y)
    pipe = make_model(alpha).fit(X.to_numpy()[m], y[m])
    scaler, ridge = pipe[0], pipe[1]
    spread = np.nanmedian(X["spread_bps"])
    if threshold_bps is None:
        threshold_bps = 2 * fee_bps + float(spread)
    ts = df["ts"].to_numpy()
    return LinearSignal(
        features=list(X.columns),
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        coef=ridge.coef_.tolist(),
        intercept=float(ridge.intercept_),
        horizon_s=horizon_s,
        threshold_bps=float(threshold_bps),
        fee_bps=fee_bps,
        trained_rows=int(m.sum()),
        trained_from_ts=int(ts[0]),
        trained_to_ts=int(ts[-1]),
    )
