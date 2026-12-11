"""Probabilistic price forecasts and risk-aware battery scheduling.

1. Quantile forecasts. One gradient-boosted model per quantile level tau (pinball loss), same
   features and retraining schedule as the point forecast.
2. Joint scenarios. Quantiles are hour by hour; a battery schedule depends on how hours move
   together. We use an empirical copula: for each past day we record the probability integral
   transform u_h = F_h(p_h) of the realized price under that day's forecast, and map a past
   day's whole vector u through today's quantile functions, p_h = Q_h(u_h). This keeps the
   cross-hour dependence that history showed while conditioning the margins on today.
3. Scheduling. A day-ahead schedule is one fixed vector settled at realized prices, and revenue
   is linear in price, so a risk-neutral bidder should schedule on the conditional MEAN price.
   The point models are trained on absolute error and estimate the MEDIAN, which sits below the
   mean when spikes skew prices upward. We compare scheduling on the scenario mean with a
   CVaR schedule that maximizes (1 - lam) E[R] + lam CVaR_alpha(R), where R is daily revenue.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import bmat, csr_matrix, diags, eye, hstack, vstack
from sklearn.ensemble import HistGradientBoostingRegressor

from .battery import Battery
from .forecast import make_features

TAUS = np.array([0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98])


def quantile_forecasts(prices: pd.Series, start: str, retrain_every_days: int = 30,
                       fund: pd.DataFrame | None = None) -> pd.DataFrame:
    """Hourly forecasts at each level in TAUS, expanding window, sorted to remove crossing."""
    feats = make_features(prices, fund)
    price_cols = [c for c in feats.columns if not c.startswith(("load", "wind", "solar", "net_load", "d2_"))]
    feats = feats.dropna(subset=price_cols)
    X, y = feats.drop(columns="y"), feats["y"]
    days = pd.date_range(pd.Timestamp(start), prices.index.max().normalize(), freq="D")
    out = []
    for k in range(0, len(days), retrain_every_days):
        block = days[k : k + retrain_every_days]
        train = X.index < block[0]
        mask = (X.index >= block[0]) & (X.index < block[-1] + pd.Timedelta("1D"))
        if not mask.any():
            continue
        cols = []
        for tau in TAUS:
            m = HistGradientBoostingRegressor(loss="quantile", quantile=tau, max_iter=300,
                                              learning_rate=0.05, random_state=0)
            cols.append(m.fit(X[train], y[train]).predict(X[mask]))
        out.append(pd.DataFrame(np.sort(np.column_stack(cols), axis=1), index=X.index[mask], columns=TAUS))
        print(f"  quantile models trained through {block[0].date()}", flush=True)
    return pd.concat(out)


def _tail_scales(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exponential tail scales fitted to the two outermost quantiles on each side."""
    lo = (q[..., 1] - q[..., 0]) / np.log(TAUS[1] / TAUS[0])
    hi = (q[..., -1] - q[..., -2]) / np.log((1 - TAUS[-2]) / (1 - TAUS[-1]))
    return np.maximum(lo, 1e-3), np.maximum(hi, 1e-3)


def quantile_fn(q: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Q(u) for one hour's forecast quantiles q (n_tau,): linear between them, exponential tails."""
    s_lo, s_hi = _tail_scales(q)
    out = np.interp(u, TAUS, q)
    below, above = u < TAUS[0], u > TAUS[-1]
    out[below] = q[0] + s_lo * np.log(u[below] / TAUS[0])
    out[above] = q[-1] + s_hi * np.log((1 - TAUS[-1]) / (1 - u[above]))
    return out


def pit(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """F(p) under the same piecewise quantile function, for one day (24, n_tau) and (24,)."""
    s_lo, s_hi = _tail_scales(q)
    u = np.empty(24)
    for h in range(24):
        if p[h] < q[h, 0]:
            u[h] = TAUS[0] * np.exp((p[h] - q[h, 0]) / s_lo[h])
        elif p[h] > q[h, -1]:
            u[h] = 1 - (1 - TAUS[-1]) * np.exp(-(p[h] - q[h, -1]) / s_hi[h])
        else:
            u[h] = np.interp(p[h], q[h], TAUS)
    return np.clip(u, 1e-4, 1 - 1e-4)


def scenarios(qday: np.ndarray, u_hist: np.ndarray) -> np.ndarray:
    """Map each past day's PIT vector (S, 24) through today's quantile functions (24, n_tau)."""
    S = u_hist.shape[0]
    out = np.empty((S, 24))
    for h in range(24):
        out[:, h] = quantile_fn(qday[h], u_hist[:, h])
    return out


def cvar_schedule(scen: np.ndarray, b: Battery, lam: float, alpha: float = 0.1) -> dict:
    """max (1 - lam) mean_s R_s + lam CVaR_alpha(R) over one fixed daily schedule.

    Variables (c, d, s, eta, z_1..z_S), with CVaR_alpha(R) = max_eta eta - mean_s z_s / alpha,
    z_s >= eta - R_s, z_s >= 0, and R_s = pi_s'(d - c) - k 1'd.
    """
    S, T = scen.shape
    pbar = scen.mean(axis=0)
    # objective (minimize the negative)
    obj = np.concatenate([
        (1 - lam) * pbar, -(1 - lam) * (pbar - b.cycle_cost), np.zeros(T),
        [-lam], np.full(S, lam / (alpha * S)),
    ])
    # z_s - eta + R_s >= 0  ->  -pi_s'c + (pi_s - k)'d - eta + z_s >= 0  ->  written as <= 0
    A_ub = hstack([
        csr_matrix(scen), csr_matrix(-(scen - b.cycle_cost)), csr_matrix((S, T)),
        csr_matrix(np.ones((S, 1))), -eye(S),
    ], format="csr")
    b_ub = np.zeros(S)
    shift = eye(T) - diags([np.ones(T - 1)], [-1], shape=(T, T))
    dyn = hstack([-b.eta_charge * eye(T), (1 / b.eta_discharge) * eye(T), shift,
                  csr_matrix((T, 1 + S))], format="csr")
    end = csr_matrix(([1.0], ([0], [3 * T - 1])), shape=(1, 3 * T + 1 + S))
    A_eq = vstack([dyn, end], format="csr")
    s0 = b.soc_init_frac * b.energy_mwh
    b_eq = np.zeros(T + 1)
    b_eq[0] = s0
    b_eq[-1] = s0
    bounds = ([(0, b.power_mw)] * (2 * T)
              + [(b.soc_min_frac * b.energy_mwh, b.soc_max_frac * b.energy_mwh)] * T
              + [(None, None)] + [(0, None)] * S)
    res = linprog(obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return {"charge": res.x[:T], "discharge": res.x[T : 2 * T], "soc": res.x[2 * T : 3 * T]}


def pinball(qdf: pd.DataFrame, prices: pd.Series) -> float:
    y = prices.reindex(qdf.index).to_numpy()[:, None]
    e = y - qdf.to_numpy()
    return float(np.mean(np.maximum(TAUS * e, (TAUS - 1) * e)))
