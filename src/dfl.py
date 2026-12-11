"""Decision-focused learning: train a price forecaster on battery revenue, not price error.

A forecast is only used to pick tomorrow's battery schedule, so the loss that matters is the
revenue lost by acting on it. We compare two forecasters from the same linear model class,
p_hat_h = mu + sigma * theta' phi_h, trained on the same days:

  MSE   ridge regression on prices
  SPO+  the convex surrogate of decision regret from Elmachtoub and Grigas,
        "Smart 'Predict, then Optimize'" (Management Science, 2022)

In minimization form the daily LP has cost C(p)'w = -p'x + k 1'd, where w = (c, d, s) and
x = d - c is net discharge. For true prices p, the SPO+ loss of a forecast p_hat is

  l(p_hat, p) = max_w {(C(p) - 2 C(p_hat))'w} + 2 C(p_hat)' w*(p) - z*(p),

and since 2 C(p_hat) - C(p) = C(2 p_hat - p) (the cycling cost k is unchanged), a subgradient
with respect to p_hat is

  g = 2 (x_tilde - x*),   x* = net schedule at p,   x_tilde = net schedule at 2 p_hat - p.

So each SGD step costs one LP solve. The chain rule through p_hat = mu + sigma theta' phi gives
the update for theta.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .battery import Battery, schedule_day
from .forecast import make_features

CONT = ["lag_24", "lag_48", "lag_72", "lag_168", "lag_336",
        "prev_mean", "prev_max", "prev_min", "prev_std", "week_mean_same_hour"]


def daily_tensors(prices: pd.Series) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """Raw features as (days, 24, n_cont) plus calendar columns, and targets (days, 24)."""
    f = make_features(prices).dropna()
    day = f.index.normalize()
    full = f.groupby(day).size()
    days = full.index[full == 24]
    f = f[day.isin(days)]
    D = len(days)
    cont = f[CONT].to_numpy().reshape(D, 24, len(CONT))
    doy = f.index.dayofyear.to_numpy().reshape(D, 24)
    dow = f["dow"].to_numpy().reshape(D, 24)
    cal = np.stack([np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
                    (dow >= 5).astype(float)], axis=-1)
    y = f["y"].to_numpy().reshape(D, 24)
    return pd.DatetimeIndex(days), np.concatenate([cont, cal], axis=-1), y


class Design:
    """Robust-scaled features with hour-specific intercepts and slopes on lag_24 and prev_mean."""

    def __init__(self, raw_train: np.ndarray, y_train: np.ndarray):
        flat = raw_train[..., : len(CONT)].reshape(-1, len(CONT))
        self.med = np.median(flat, axis=0)
        q75, q25 = np.percentile(flat, [75, 25], axis=0)
        self.iqr = np.maximum(q75 - q25, 1e-6)
        self.mu = float(np.median(y_train))
        self.sigma = float(np.subtract(*np.percentile(y_train, [75, 25])))

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        D = raw.shape[0]
        z = np.clip((raw[..., : len(CONT)] - self.med) / self.iqr, -10, 10)
        cal = raw[..., len(CONT):]
        eye = np.broadcast_to(np.eye(24), (D, 24, 24))
        lag24 = z[..., [CONT.index("lag_24")]]
        pmean = z[..., [CONT.index("prev_mean")]]
        return np.concatenate([eye, eye * lag24, eye * pmean, z, cal], axis=-1)

    def price(self, phi: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return self.mu + self.sigma * (phi @ theta)


def fit_mse(phi: np.ndarray, y: np.ndarray, design: Design, ridge: float = 1.0) -> np.ndarray:
    X = phi.reshape(-1, phi.shape[-1])
    t = (y.reshape(-1) - design.mu) / design.sigma
    A = X.T @ X + ridge * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ t)


def net(sched: dict) -> np.ndarray:
    return sched["discharge"] - sched["charge"]


def fit_spo(phi: np.ndarray, y: np.ndarray, design: Design, theta0: np.ndarray, b: Battery,
            x_star: np.ndarray, epochs: int, lr: float = 1e-3, weight_decay: float = 1e-4,
            seed: int = 0) -> np.ndarray:
    """Adam on the SPO+ subgradient, one day per step, warm-started at theta0."""
    rng = np.random.default_rng(seed)
    theta = theta0.copy()
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    step = 0
    for _ in range(epochs):
        for i in rng.permutation(len(y)):
            p_hat = design.price(phi[i], theta)
            x_tilde = net(schedule_day(2 * p_hat - y[i], b))
            g_price = 2 * (x_tilde - x_star[i]) / b.power_mw          # d loss / d p_hat, scaled
            g = design.sigma * phi[i].T @ g_price + weight_decay * (theta - theta0)
            step += 1
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            theta -= lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
    return theta


def rolling_forecasts(prices: pd.Series, test_start: str, b: Battery, retrain_every_days: int = 30,
                      first_epochs: int = 10, update_epochs: int = 2, clip_pct: float = 99.5,
                      verbose: bool = True) -> tuple[pd.Series, pd.Series]:
    """Expanding-window MSE and SPO+ forecasts over the test period, retrained every month.

    Training targets are clipped at the training set's `clip_pct` percentile for both models,
    so a handful of extreme hours do not dominate either fit. Evaluation always uses raw prices.
    """
    days, raw, y = daily_tensors(prices)
    test_days = days[days >= pd.Timestamp(test_start)]
    out_mse, out_spo = [], []
    theta_spo = None
    for k in range(0, len(test_days), retrain_every_days):
        block = test_days[k : k + retrain_every_days]
        train = days < block[0]
        design = Design(raw[train], y[train])
        phi_tr = design(raw[train])
        hi = np.percentile(y[train], clip_pct)
        lo = np.percentile(y[train], 100 - clip_pct)
        y_tr = np.clip(y[train], lo, hi)
        # optimal schedules at the (clipped) training prices; recomputed because the clip moves
        x_star = np.stack([net(schedule_day(row, b)) for row in y_tr])

        theta_mse = fit_mse(phi_tr, y_tr, design)
        start = theta_mse if theta_spo is None else theta_spo
        epochs = first_epochs if theta_spo is None else update_epochs
        theta_spo = fit_spo(phi_tr, y_tr, design, start, b, x_star, epochs)
        if verbose:
            print(f"  retrained through {block[0].date()} on {train.sum()} days", flush=True)

        idx = np.flatnonzero(days.isin(block))
        phi_te = design(raw[idx])
        hours = pd.DatetimeIndex(np.concatenate(
            [pd.date_range(days[i], periods=24, freq="h") for i in idx]))
        out_mse.append(pd.Series(design.price(phi_te, theta_mse).reshape(-1), index=hours))
        out_spo.append(pd.Series(design.price(phi_te, theta_spo).reshape(-1), index=hours))
    return pd.concat(out_mse).rename("linear_mse"), pd.concat(out_spo).rename("linear_spo")
