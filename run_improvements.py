"""Second round: SPO+ on top of boosting, calibrated quantiles and the CVaR frontier.

Usage:
  python run_improvements.py --data data --test-start 2025-01-01

Uses price-only features throughout, since load, wind and solar lagged 48 hours lowered
capture in the first round. Everything is cached in results/cache2/.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.battery import Battery, schedule_day, settle
from src.calibration import coverage, recalibrated
from src.data import load_dam
from src.forecast import gbm_forecast, naive_forecast
from src.stacked import rolling_stacked, rolling_stacked_validated
from src.stochastic import TAUS, cvar_schedule, pinball, pit, quantile_forecasts, scenarios

warnings.filterwarnings("ignore", category=DeprecationWarning)
LAMBDAS = [0.1, 0.25, 0.5, 0.75, 0.9]


def cached(path: Path, make):
    if path.exists():
        return pd.read_pickle(path)
    obj = make()
    obj.to_pickle(path)
    return obj


def day_slice(day: pd.Timestamp) -> slice:
    return slice(day, day + pd.Timedelta("23h"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--hub", default="HB_HOUSTON")
    ap.add_argument("--test-start", default="2025-01-01")
    ap.add_argument("--warmup-start", default="2024-01-01")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    cache = args.out / "cache2"
    cache.mkdir(parents=True, exist_ok=True)
    prices = load_dam(args.data, args.hub)
    b = Battery()
    ts = pd.Timestamp(args.test_start)

    print("boosted forecasts, out-of-sample from the warm-up start", flush=True)
    gbm = cached(cache / "gbm_oos_2024.pkl", lambda: gbm_forecast(prices, args.warmup_start))
    print("stacked correction layers (MSE and SPO+)", flush=True)
    stacked = cached(cache / "stacked.pkl",
                     lambda: pd.concat(rolling_stacked(prices, gbm, args.test_start, b), axis=1))
    print("SPO+ layer with early stopping on held-out revenue", flush=True)
    validated = cached(cache / "stacked_val.pkl",
                       lambda: rolling_stacked_validated(prices, gbm, args.test_start, b))
    print("price-only quantile forecasts", flush=True)
    qdf = cached(cache / "quantiles_price.pkl", lambda: quantile_forecasts(prices, args.warmup_start))

    qdays = qdf.index.normalize().unique()
    pits = {}
    for day in qdays:
        q = qdf.loc[day_slice(day)].to_numpy()
        p = prices.loc[day_slice(day)].to_numpy()
        if q.shape == (24, len(TAUS)) and len(p) == 24:
            pits[day] = pit(q, p)

    point = {
        "naive": naive_forecast(prices).loc[ts:],
        "gbm": gbm.loc[ts:],
        "gbm_mse_layer": stacked["gbm_mse_layer"],
        "gbm_spo_layer": stacked["gbm_spo_layer"],
        "gbm_spo_validated": validated,
    }

    print("backtest", flush=True)
    rows = []
    for day in [d for d in qdays if d >= ts]:
        sl = day_slice(day)
        actual = prices.loc[sl].to_numpy()
        q = qdf.loc[sl].to_numpy()
        if len(actual) != 24 or q.shape != (24, len(TAUS)):
            continue
        row = {"day": day, "perfect": settle(schedule_day(actual, b), actual, b)}
        for name, f in point.items():
            fc = f.loc[sl].to_numpy()
            row[name] = settle(schedule_day(fc, b), actual, b) if len(fc) == 24 else np.nan
        hist365 = np.array([pits[d] for d in pits if day - pd.Timedelta("365D") <= d < day])
        hist90 = np.array([pits[d] for d in pits if day - pd.Timedelta("90D") <= d < day])
        scen = scenarios(q, hist365)
        row["scenario_mean"] = settle(schedule_day(scen.mean(axis=0), b), actual, b)
        row["scenario_mean_90d"] = settle(schedule_day(scenarios(q, hist90).mean(axis=0), b), actual, b)
        for lam in LAMBDAS:
            row[f"cvar_lam{lam}"] = settle(cvar_schedule(scen, b, lam=lam), actual, b)
        rows.append(row)
    res = pd.DataFrame(rows).set_index("day").dropna()
    res.to_csv(args.out / "improved_daily_revenue.csv")

    test_hours = prices.index[(prices.index >= ts) & prices.index.normalize().isin(res.index)]
    summary = []
    for s in [c for c in res.columns if c != "perfect"]:
        r = res[s]
        line = {"strategy": s, "capture_%": 100 * r.sum() / res["perfect"].sum(),
                "revenue_$M": r.sum() / 1e6, "worst_5%_day_$k": np.percentile(r, 5) / 1e3,
                "CVaR10_day_$k": r[r <= np.percentile(r, 10)].mean() / 1e3,
                "losing_days": int((r < 0).sum())}
        if s in point:
            f = point[s].reindex(test_hours)
            line["MAE_$/MWh"] = float(np.nanmean(np.abs(f - prices.reindex(test_hours))))
        summary.append(line)
    summary = pd.DataFrame(summary).set_index("strategy").round(2)
    summary.to_csv(args.out / "improved_summary.csv")
    print(summary.to_string())
    print(f"\nperfect foresight revenue: ${res['perfect'].sum() / 1e6:.2f}M over {len(res)} days")

    qt = qdf.loc[qdf.index >= ts]
    qcal = recalibrated(qdf, pits, args.test_start)
    cal = pd.DataFrame({"raw": coverage(qt, prices), "recalibrated": coverage(qcal, prices)})
    cal.loc["pinball $/MWh"] = [pinball(qt, prices), pinball(qcal, prices)]
    cal.round(3).to_csv(args.out / "calibration.csv")
    print("\nquantile calibration (nominal 50%, 90%, 96%)\n" + cal.round(3).to_string())

    fig, ax = plt.subplots(figsize=(7, 4.5))
    frontier = ["scenario_mean"] + [f"cvar_lam{lam}" for lam in LAMBDAS]
    ax.plot(summary.loc[frontier, "losing_days"], summary.loc[frontier, "capture_%"], "o-", label="CVaR, lambda 0 to 0.9")
    for s in ["gbm", "gbm_spo_validated", "naive"]:
        ax.plot(summary.loc[s, "losing_days"], summary.loc[s, "capture_%"], "s", label=s)
    ax.set_xlabel("losing days out of %d" % len(res))
    ax.set_ylabel("capture of perfect-foresight revenue (%)")
    ax.set_title("Revenue vs. downside, HB_HOUSTON day-ahead")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / "risk_return_frontier.png", dpi=150)


if __name__ == "__main__":
    main()
