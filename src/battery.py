"""Daily price-taking battery arbitrage as a linear program.

For one operating day with hourly prices p_t, t = 1..T, choose charge c_t, discharge d_t and
state of charge s_t (all MW or MWh, nonnegative) to

    maximize   sum_t  p_t (d_t - c_t)  -  k d_t
    subject to s_t = s_{t-1} + eta_c c_t - d_t / eta_d       t = 1..T
               0 <= c_t, d_t <= P,   E_min <= s_t <= E_max
               s_0 = s_T = s_init

where k is a per-MWh discharge (cycling) cost. The battery is a price taker, so its schedule
does not move prices. With negative prices the LP may charge and discharge in the same hour,
which a binary mode variable would rule out; we report how often that happens.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import bmat, eye, diags


@dataclass(frozen=True)
class Battery:
    power_mw: float = 100.0
    energy_mwh: float = 200.0
    eta_charge: float = 0.93       # one-way charging efficiency
    eta_discharge: float = 0.93    # one-way discharging efficiency (about 86% round trip)
    soc_min_frac: float = 0.05
    soc_max_frac: float = 0.95
    soc_init_frac: float = 0.50
    cycle_cost: float = 5.0        # $/MWh discharged, a proxy for degradation


def schedule_day(prices: np.ndarray, b: Battery) -> dict:
    """Solve the daily LP against `prices` and return the schedule."""
    T = len(prices)
    # variable order: c (T), d (T), s (T)
    cost = np.concatenate([prices, -prices + b.cycle_cost, np.zeros(T)])  # linprog minimizes

    # s_t - s_{t-1} - eta_c c_t + d_t / eta_d = 0, with s_0 = s_init moved to the right-hand side
    shift = eye(T, format="csr") - diags([np.ones(T - 1)], [-1], shape=(T, T), format="csr")
    A_eq = bmat([[-b.eta_charge * eye(T), (1.0 / b.eta_discharge) * eye(T), shift]], format="csr")
    s_init = b.soc_init_frac * b.energy_mwh
    b_eq = np.zeros(T)
    b_eq[0] = s_init
    # end the day where it started so days are independent
    end_row = np.zeros(3 * T)
    end_row[-1] = 1.0
    A_eq = bmat([[A_eq], [end_row.reshape(1, -1)]], format="csr")
    b_eq = np.append(b_eq, s_init)

    bounds = [(0, b.power_mw)] * (2 * T) + [
        (b.soc_min_frac * b.energy_mwh, b.soc_max_frac * b.energy_mwh)
    ] * T
    res = linprog(cost, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    c, d, s = res.x[:T], res.x[T : 2 * T], res.x[2 * T :]
    return {"charge": c, "discharge": d, "soc": s}


def settle(schedule: dict, prices: np.ndarray, b: Battery) -> float:
    """Revenue of a fixed schedule at realized prices, net of cycling cost ($)."""
    c, d = schedule["charge"], schedule["discharge"]
    return float(np.sum(prices * (d - c)) - b.cycle_cost * np.sum(d))
