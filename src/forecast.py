"""Day-ahead price forecasts that only use information available before the DAM closes.

ERCOT's day-ahead market for operating day D closes the morning of D-1, so when bidding we
know DAM prices through day D-1 (cleared on D-2) but nothing from day D. Every feature
below is lagged at least 24 hours relative to the hour it predicts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def make_features(prices: pd.Series, fund: pd.DataFrame | None = None) -> pd.DataFrame:
    """Price-lag and calendar features, plus load, wind and solar features when `fund` is given."""
    df = pd.DataFrame({"y": prices})
    idx = prices.index
    df["hour"] = idx.hour
    df["dow"] = idx.dayofweek
    df["month"] = idx.month
    for lag in (24, 48, 72, 168, 336):
        df[f"lag_{lag}"] = prices.shift(lag)
    # summary of the most recent full day we know (D-1)
    daily = prices.groupby(idx.normalize())
    prev = pd.DataFrame({
        "prev_mean": daily.mean(),
        "prev_max": daily.max(),
        "prev_min": daily.min(),
        "prev_std": daily.std(),
    }).shift(1)
    prev_hourly = prev.reindex(idx.normalize())
    prev_hourly.index = idx
    df = pd.concat([df, prev_hourly], axis=1)
    df["week_mean_same_hour"] = prices.shift(24).rolling(24 * 7, min_periods=24).mean()
    if fund is not None:
        from .fundamentals import fundamental_features
        df = pd.concat([df, fundamental_features(fund, idx)], axis=1)
    return df


def naive_forecast(prices: pd.Series) -> pd.Series:
    """Yesterday's price at the same hour."""
    return prices.shift(24).rename("naive")


def gbm_forecast(prices: pd.Series, test_start: str, retrain_every_days: int = 30,
                 fund: pd.DataFrame | None = None) -> pd.Series:
    """Gradient-boosted forecast, retrained on an expanding window every `retrain_every_days`.

    Trained on absolute-error loss so occasional scarcity spikes do not dominate the fit.
    """
    feats = make_features(prices, fund)
    price_cols = [c for c in feats.columns if not c.startswith(("load", "wind", "solar", "net_load", "d2_"))]
    feats = feats.dropna(subset=price_cols)  # gradient boosting handles missing fundamentals natively
    X = feats.drop(columns="y")
    y = feats["y"]
    test_days = pd.date_range(pd.Timestamp(test_start), prices.index.max().normalize(), freq="D")
    out = []
    model = None
    for i, day in enumerate(test_days):
        if model is None or i % retrain_every_days == 0:
            train = X.index < day
            model = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=300, learning_rate=0.05, random_state=0
            ).fit(X[train], y[train])
            print(f"  gbm trained through {day.date()}", flush=True)
        mask = (X.index >= day) & (X.index < day + pd.Timedelta(days=1))
        if mask.any():
            out.append(pd.Series(model.predict(X[mask]), index=X.index[mask]))
    return pd.concat(out).rename("gbm_fund" if fund is not None else "gbm")
