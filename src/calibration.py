"""Recalibrating quantile forecasts with their own recent track record.

If the forecast distribution were calibrated, the PIT values u = F(p) of realized prices
would be uniform on [0, 1]. The full run found the 90% interval covering only about 81% of
prices, so the PITs pile up near 0 and 1. Following Kuleshov, Fenner and Ermon (ICML 2018),
each nominal level tau is mapped to the empirical tau-quantile of recent PITs,

    tau' = quantile(recent PITs, tau),    calibrated q_tau = Q(tau'),

which widens the intervals by exactly as much as recent history says they were too narrow.

Note on the scenarios. The copula in src/stochastic.py builds scenarios as Q(u) with u drawn
from past PIT vectors, so the scenario margins already follow the empirical PIT distribution.
This recalibration therefore changes the reported intervals, not the scenario-based schedules.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .stochastic import TAUS, quantile_fn


def recalibrated(qdf: pd.DataFrame, pits: dict, start: str, window_days: int = 365,
                 min_days: int = 60) -> pd.DataFrame:
    """Calibrated quantiles at the nominal TAUS levels for every test day from `start`."""
    out = []
    days = sorted(d for d in qdf.index.normalize().unique() if d >= pd.Timestamp(start))
    pit_days = np.array(sorted(pits))
    for day in days:
        q = qdf.loc[day : day + pd.Timedelta("23h")].to_numpy()
        if q.shape != (24, len(TAUS)):
            continue
        past = [pits[d] for d in pit_days if day - pd.Timedelta(f"{window_days}D") <= d < day]
        if len(past) < min_days:
            out.append(pd.DataFrame(q, index=pd.date_range(day, periods=24, freq="h"), columns=TAUS))
            continue
        u = np.concatenate(past)
        tau_new = np.quantile(u, TAUS)
        cal = np.stack([quantile_fn(q[h], tau_new.copy()) for h in range(24)])
        out.append(pd.DataFrame(np.sort(cal, axis=1), index=pd.date_range(day, periods=24, freq="h"), columns=TAUS))
    return pd.concat(out)


def coverage(qdf: pd.DataFrame, prices: pd.Series) -> dict:
    y = prices.reindex(qdf.index)
    return {
        "50% interval": float(np.mean((y >= qdf[0.25]) & (y <= qdf[0.75]))),
        "90% interval": float(np.mean((y >= qdf[0.05]) & (y <= qdf[0.95]))),
        "96% interval": float(np.mean((y >= qdf[0.02]) & (y <= qdf[0.98]))),
    }
