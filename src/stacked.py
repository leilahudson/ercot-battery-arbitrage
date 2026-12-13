"""Decision-focused correction on top of the boosted forecast.

The plain SPO+ experiment (src/dfl.py) changes the loss but keeps a weak linear model, so
SPO+ has to learn the whole price shape from scratch. Here the boosted forecast b_h does the
heavy lifting and a small linear layer only reshapes it:

    p_hat_h = b_h + sigma * theta' phi_h,     theta = 0 reproduces boosting exactly.

phi_h holds 24 hour indicators (a per-hour shift) and 24 hour indicators times the
standardized boosted forecast (a per-hour scale), plus the day's boosted mean, peak and
peak-to-trough spread. The layer is trained two ways on the same days:

  MSE   ridge regression on the residual (y - b) / sigma, the control
  SPO+  starting from theta = 0, so it can only move away from boosting where that
        raises in-sample revenue

The boosted forecasts used for training are themselves out-of-sample (walk-forward from
January 2024), otherwise the layer would learn to correct an overfit in-sample forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .battery import Battery, schedule_day, settle
from .dfl import fit_spo, net


class StackDesign:
    """Same interface as dfl.Design: price(phi, theta) = mu + sigma * phi @ theta.

    The first column of phi is b / sigma. With its coefficient at 1 (the MSE layer, and the
    SPO+ starting point), price = b + sigma * (rest of phi) @ (rest of theta)."""

    def __init__(self, base_train: np.ndarray, y_train: np.ndarray):
        self.mu = 0.0
        self.sigma = float(np.subtract(*np.percentile(y_train, [75, 25])))
        self.b_med = float(np.median(base_train))
        self.b_iqr = float(np.subtract(*np.percentile(base_train, [75, 25])))

    def __call__(self, base: np.ndarray) -> np.ndarray:
        D = base.shape[0]
        z = np.clip((base - self.b_med) / self.b_iqr, -10, 10)
        eye = np.broadcast_to(np.eye(24), (D, 24, 24))
        daily = np.stack([z.mean(axis=1), z.max(axis=1), z.max(axis=1) - z.min(axis=1)], axis=1)
        daily = np.broadcast_to(daily[:, None, :], (D, 24, 3))
        return np.concatenate([(base / self.sigma)[..., None], eye, eye * z[..., None], daily], axis=-1)

    def price(self, phi: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return self.mu + self.sigma * (phi @ theta)


def _daily(series: pd.Series, days: pd.DatetimeIndex) -> np.ndarray:
    return np.stack([series.loc[d : d + pd.Timedelta("23h")].to_numpy() for d in days])


def rolling_stacked(prices: pd.Series, base: pd.Series, test_start: str, b: Battery,
                    retrain_every_days: int = 30, first_epochs: int = 10, update_epochs: int = 2,
                    ridge: float = 1.0, clip_pct: float = 99.5,
                    verbose: bool = True) -> tuple[pd.Series, pd.Series]:
    """Walk-forward MSE and SPO+ correction layers on an out-of-sample base forecast."""
    day_index = base.index.normalize()
    counts = base.groupby(day_index).size()
    days = counts.index[counts == 24]
    days = pd.DatetimeIndex([d for d in days if len(prices.loc[d : d + pd.Timedelta("23h")]) == 24])
    B = _daily(base, days)
    Y = _daily(prices, days)
    test_days = days[days >= pd.Timestamp(test_start)]

    out_mse, out_spo = [], []
    theta_spo = None
    for k in range(0, len(test_days), retrain_every_days):
        block = test_days[k : k + retrain_every_days]
        train = days < block[0]
        design = StackDesign(B[train], Y[train])
        phi_tr = design(B[train])
        lo, hi = np.percentile(Y[train], [100 - clip_pct, clip_pct])
        y_tr = np.clip(Y[train], lo, hi)
        x_star = np.stack([net(schedule_day(row, b)) for row in y_tr])

        F = phi_tr.shape[-1]
        X = phi_tr[..., 1:].reshape(-1, F - 1)
        r = ((y_tr - B[train]) / design.sigma).reshape(-1)
        rest = np.linalg.solve(X.T @ X + ridge * np.eye(F - 1), X.T @ r)
        theta_mse = np.concatenate([[1.0], rest])

        theta0 = np.zeros(F)
        theta0[0] = 1.0
        start = theta0 if theta_spo is None else theta_spo
        epochs = first_epochs if theta_spo is None else update_epochs
        # SPO+ may also learn a scale on the boosted forecast (theta[0], starting at 1);
        # weight decay pulls toward the warm start
        theta_spo = fit_spo(phi_tr, y_tr, design, start, b, x_star, epochs)
        if verbose:
            print(f"  stacked layer retrained through {block[0].date()} on {train.sum()} days", flush=True)

        idx = np.flatnonzero(days.isin(block))
        phi_te = design(B[idx])
        hours = pd.DatetimeIndex(np.concatenate([pd.date_range(days[i], periods=24, freq="h") for i in idx]))
        out_mse.append(pd.Series(design.price(phi_te, theta_mse).reshape(-1), index=hours))
        out_spo.append(pd.Series(design.price(phi_te, theta_spo).reshape(-1), index=hours))
    return pd.concat(out_mse).rename("gbm_mse_layer"), pd.concat(out_spo).rename("gbm_spo_layer")


def rolling_stacked_validated(prices: pd.Series, base: pd.Series, test_start: str, b: Battery,
                              retrain_every_days: int = 30, val_days: int = 60, max_epochs: int = 4,
                              clip_pct: float = 99.5, verbose: bool = True) -> pd.Series:
    """SPO+ layer with early stopping on held-out revenue.

    At each monthly retrain the last `val_days` training days are held out. Starting from
    plain boosting (epoch 0), SPO+ runs one pass at a time on the remaining days, and the
    version that earns the most on the held-out days is kept, so the layer leaves boosting
    unchanged unless recent data says the correction pays. Only past data is used.
    """
    day_index = base.index.normalize()
    counts = base.groupby(day_index).size()
    days = counts.index[counts == 24]
    days = pd.DatetimeIndex([d for d in days if len(prices.loc[d : d + pd.Timedelta("23h")]) == 24])
    B = _daily(base, days)
    Y = _daily(prices, days)
    test_days = days[days >= pd.Timestamp(test_start)]

    out, chosen = [], []
    for k in range(0, len(test_days), retrain_every_days):
        block = test_days[k : k + retrain_every_days]
        train_idx = np.flatnonzero(days < block[0])
        fit_idx, val_idx = train_idx[:-val_days], train_idx[-val_days:]
        design = StackDesign(B[fit_idx], Y[fit_idx])
        lo, hi = np.percentile(Y[fit_idx], [100 - clip_pct, clip_pct])
        y_fit = np.clip(Y[fit_idx], lo, hi)
        phi_fit, phi_val = design(B[fit_idx]), design(B[val_idx])
        x_star = np.stack([net(schedule_day(row, b)) for row in y_fit])

        def val_revenue(theta):
            p_hat = design.price(phi_val, theta)
            return sum(settle(schedule_day(p_hat[j], b), Y[val_idx][j], b) for j in range(len(val_idx)))

        theta = np.zeros(phi_fit.shape[-1])
        theta[0] = 1.0
        best_theta, best_rev, best_ep = theta.copy(), val_revenue(theta), 0
        for ep in range(1, max_epochs + 1):
            theta = fit_spo(phi_fit, y_fit, design, theta, b, x_star, epochs=1, seed=ep)
            rev = val_revenue(theta)
            if rev > best_rev:
                best_theta, best_rev, best_ep = theta.copy(), rev, ep
        chosen.append(best_ep)
        if verbose:
            print(f"  validated layer through {block[0].date()}: kept epoch {best_ep}", flush=True)

        idx = np.flatnonzero(days.isin(block))
        hours = pd.DatetimeIndex(np.concatenate([pd.date_range(days[i], periods=24, freq="h") for i in idx]))
        out.append(pd.Series(design.price(design(B[idx]), best_theta).reshape(-1), index=hours))
    res = pd.concat(out).rename("gbm_spo_validated")
    res.attrs["epochs_chosen"] = chosen
    return res

