"""Backtest day-ahead battery arbitrage in ERCOT under perfect foresight, a naive forecast
and a gradient-boosted forecast.

Usage:
  python run.py --data data/ --hub HB_HOUSTON --test-start 2025-01-01
  python run.py --synthetic            # pipeline check without real data
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.battery import Battery, schedule_day, settle
from src.data import load_dam, synthetic_prices
from src.forecast import gbm_forecast, naive_forecast


def backtest(prices: pd.Series, forecasts: dict[str, pd.Series], b: Battery) -> pd.DataFrame:
    """Schedule each day on each forecast, settle at realized DAM prices."""
    rows = []
    days = forecasts["gbm"].index.normalize().unique()
    for day in days:
        sl = slice(day, day + pd.Timedelta(hours=23))
        actual = prices[sl].to_numpy()
        if len(actual) != 24 or np.isnan(actual).any():
            continue
        row = {"day": day}
        pf = schedule_day(actual, b)
        row["perfect"] = settle(pf, actual, b)
        row["simultaneous_hours"] = int(np.sum((pf["charge"] > 1e-6) & (pf["discharge"] > 1e-6)))
        for name, f in forecasts.items():
            fc = f[sl].to_numpy()
            if len(fc) != 24 or np.isnan(fc).any():
                row[name] = np.nan
                continue
            row[name] = settle(schedule_day(fc, b), actual, b)
        rows.append(row)
    return pd.DataFrame(rows).set_index("day")


def summarize(res: pd.DataFrame, prices: pd.Series, forecasts: dict[str, pd.Series], b: Battery) -> pd.DataFrame:
    out = []
    groups = {"all": res}
    for yr, g in res.groupby(res.index.year):
        groups[str(yr)] = g
    season = res.index.month.map(lambda m: "summer (Jun-Sep)" if 6 <= m <= 9 else "rest of year")
    for s, g in res.groupby(season):
        groups[s] = g
    for label, g in groups.items():
        r = {"period": label, "days": len(g),
             "perfect_$per_kW_yr": g["perfect"].sum() / (b.power_mw * 1000) * 365 / len(g)}
        for name in forecasts:
            r[f"{name}_capture_%"] = 100 * g[name].sum() / g["perfect"].sum()
            fc = forecasts[name].reindex(prices.index)
            mask = prices.index.normalize().isin(g.index)
            r[f"{name}_MAE_$/MWh"] = float(np.nanmean(np.abs(fc[mask] - prices[mask])))
        out.append(r)
    return pd.DataFrame(out).set_index("period").round(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--hub", default="HB_HOUSTON")
    ap.add_argument("--test-start", default="2025-01-01")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    prices = synthetic_prices() if args.synthetic else load_dam(args.data, args.hub)
    b = Battery()
    forecasts = {
        "naive": naive_forecast(prices).loc[args.test_start:],
        "gbm": gbm_forecast(prices, args.test_start),
    }
    res = backtest(prices, forecasts, b)
    summary = summarize(res, prices, forecasts, b)

    args.out.mkdir(exist_ok=True)
    res.to_csv(args.out / "daily_revenue.csv")
    summary.to_csv(args.out / "summary.csv")
    print(summary.to_string())
    print(f"\ndays where the LP charged and discharged in the same hour: {(res['simultaneous_hours'] > 0).sum()}")

    fig, ax = plt.subplots(figsize=(9, 4))
    for col in ["perfect", "gbm", "naive"]:
        ax.plot(res.index, res[col].cumsum() / 1e6, label=col)
    ax.set_ylabel("cumulative revenue ($M)")
    ax.set_title(f"100 MW / 200 MWh battery, {'synthetic' if args.synthetic else args.hub} DAM")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "cumulative_revenue.png", dpi=150)


if __name__ == "__main__":
    main()
