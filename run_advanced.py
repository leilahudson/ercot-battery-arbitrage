"""Compare point, decision-focused and probabilistic strategies for day-ahead battery arbitrage.

Usage:
  python run_advanced.py --data data --fund fund --hub HB_HOUSTON --test-start 2025-01-01

--data  folder with ERCOT DAMLZHBSPP_<year>.zip (NP4-180-ER)
--fund  optional folder with Native_Load_<year>.zip and IntGenbyFuel<year>.xlsx
        (or FuelMixReport_PreviousYears.zip); adds load, wind and solar features

Forecasts are cached in results/cache/ so the backtest can be rerun quickly.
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
from src.data import load_dam
from src.dfl import rolling_forecasts
from src.forecast import gbm_forecast, naive_forecast
from src.fundamentals import fundamentals
from src.stochastic import TAUS, cvar_schedule, pinball, pit, quantile_forecasts, scenarios

warnings.filterwarnings("ignore", category=DeprecationWarning)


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
    ap.add_argument("--fund", type=Path, default=None)
    ap.add_argument("--hub", default="HB_HOUSTON")
    ap.add_argument("--test-start", default="2025-01-01")
    ap.add_argument("--warmup-start", default="2024-01-01", help="first day of quantile forecasts used to learn the copula")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    cache = args.out / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    prices = load_dam(args.data, args.hub)
    b = Battery()
    ts = pd.Timestamp(args.test_start)

    fund = None
    if args.fund is not None:
        print("loading load, wind and solar", flush=True)
        fund = cached(cache / "fund.pkl", lambda: fundamentals(args.fund))

    print("point forecasts", flush=True)
    point = {
        "naive": naive_forecast(prices).loc[ts:],
        "gbm_median": cached(cache / "gbm.pkl", lambda: gbm_forecast(prices, args.test_start)),
    }
    if fund is not None:
        point["gbm_fund"] = cached(cache / "gbm_fund.pkl", lambda: gbm_forecast(prices, args.test_start, fund=fund))
    print("decision-focused forecasts", flush=True)
    dfl = cached(cache / "dfl.pkl", lambda: pd.concat(rolling_forecasts(prices, args.test_start, b), axis=1))
    point["linear_mse"] = dfl["linear_mse"]
    point["linear_spo"] = dfl["linear_spo"]

    print("quantile forecasts", flush=True)
    qname = "quantiles_fund.pkl" if fund is not None else "quantiles.pkl"
    qdf = cached(cache / qname, lambda: quantile_forecasts(prices, args.warmup_start, fund=fund))

    # probability integral transforms of realized prices, one 24-vector per day
    qdays = qdf.index.normalize().unique()
    pits = {}
    for day in qdays:
        q = qdf.loc[day_slice(day)].to_numpy()
        p = prices.loc[day_slice(day)].to_numpy()
        if q.shape == (24, len(TAUS)) and len(p) == 24:
            pits[day] = pit(q, p)

    print("backtest", flush=True)
    test_days = [d for d in qdays if d >= ts]
    rows = []
    for day in test_days:
        sl = day_slice(day)
        actual = prices.loc[sl].to_numpy()
        q = qdf.loc[sl].to_numpy()
        if len(actual) != 24 or q.shape != (24, len(TAUS)):
            continue
        row = {"day": day, "perfect": settle(schedule_day(actual, b), actual, b)}
        for name, f in point.items():
            fc = f.loc[sl].to_numpy()
            row[name] = settle(schedule_day(fc, b), actual, b) if len(fc) == 24 else np.nan
        # bidder knows realized prices through day D-1 when bidding for day D
        hist = [pits[d] for d in pits if day - pd.Timedelta("365D") <= d < day]
        scen = scenarios(q, np.array(hist))
        row["scenario_mean"] = settle(schedule_day(scen.mean(axis=0), b), actual, b)
        row["cvar_lam0.5"] = settle(cvar_schedule(scen, b, lam=0.5), actual, b)
        row["cvar_lam0.9"] = settle(cvar_schedule(scen, b, lam=0.9), actual, b)
        rows.append(row)
    res = pd.DataFrame(rows).set_index("day")
    res.to_csv(args.out / "advanced_daily_revenue.csv")

    strategies = [c for c in res.columns if c != "perfect"]
    test_hours = prices.index[(prices.index >= ts) & prices.index.normalize().isin(res.index)]
    summary = []
    for s in strategies:
        r = res[s]
        line = {
            "strategy": s,
            "capture_%": 100 * r.sum() / res["perfect"].sum(),
            "revenue_$M": r.sum() / 1e6,
            "worst_5%_day_$k": np.percentile(r, 5) / 1e3,
            "CVaR10_day_$k": r[r <= np.percentile(r, 10)].mean() / 1e3,
            "losing_days": int((r < 0).sum()),
        }
        if s in point:
            f = point[s].reindex(test_hours)
            line["MAE_$/MWh"] = float(np.nanmean(np.abs(f - prices.reindex(test_hours))))
        summary.append(line)
    summary = pd.DataFrame(summary).set_index("strategy").round(2)
    summary.to_csv(args.out / "advanced_summary.csv")

    qt = qdf.loc[qdf.index >= ts]
    y = prices.reindex(qt.index)
    cover90 = float(np.mean((y >= qt[0.05]) & (y <= qt[0.95])))
    cover50 = float(np.mean((y >= qt[0.25]) & (y <= qt[0.75])))
    print(summary.to_string())
    print(f"\nperfect foresight revenue: ${res['perfect'].sum() / 1e6:.2f}M over {len(res)} days")
    print(f"quantile forecasts: pinball {pinball(qt, prices):.2f} $/MWh, "
          f"50% interval covers {cover50:.1%}, 90% interval covers {cover90:.1%}")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for col in ["perfect", "linear_spo", "scenario_mean", "gbm_fund", "gbm_median", "linear_mse", "naive"]:
        if col not in res:
            continue
        ax.plot(res.index, res[col].cumsum() / 1e6, label=col)
    ax.set_ylabel("cumulative revenue ($M)")
    ax.set_title(f"100 MW / 200 MWh battery, {args.hub} day-ahead arbitrage")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / "advanced_cumulative_revenue.png", dpi=150)


if __name__ == "__main__":
    main()
