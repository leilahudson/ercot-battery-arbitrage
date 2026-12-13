"""Paired moving-block bootstrap of revenue capture from results/advanced_daily_revenue.csv.

Days are resampled in blocks of 7 consecutive days so that week-long weather regimes stay
together. Every strategy is resampled on the same days, so differences are paired.
"""
import sys
import numpy as np
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "results/advanced_daily_revenue.csv"
res = pd.read_csv(path, index_col=0, parse_dates=True)
B, BLOCK, SEED = 5000, 7, 0
rng = np.random.default_rng(SEED)
n = len(res)
starts = rng.integers(0, n - BLOCK + 1, size=(B, int(np.ceil(n / BLOCK))))
idx = (starts[:, :, None] + np.arange(BLOCK)).reshape(B, -1)[:, :n]

vals = res.to_numpy()
cols = list(res.columns)
tot = vals[idx].sum(axis=1)                     # (B, n_strategies)
perf = tot[:, cols.index("perfect")]
cap = 100 * tot / perf[:, None]

def ci(x):
    return np.percentile(x, [2.5, 97.5])

print(f"{n} days, {B} bootstrap samples, {BLOCK}-day blocks\n")
print("capture %, point estimate and 95% interval")
for c in cols:
    if c == "perfect":
        continue
    point = 100 * res[c].sum() / res["perfect"].sum()
    lo, hi = ci(cap[:, cols.index(c)])
    print(f"  {c:15s} {point:6.1f}  [{lo:5.1f}, {hi:5.1f}]")

pairs = [("gbm_median", "naive"), ("linear_spo", "linear_mse"), ("gbm_median", "gbm_fund"),
         ("gbm_median", "scenario_mean"), ("scenario_mean", "cvar_lam0.5"),
         ("gbm", "naive"), ("gbm_spo_layer", "gbm_mse_layer"), ("gbm_spo_validated", "gbm"),
         ("gbm_spo_layer", "gbm"), ("gbm", "scenario_mean"), ("scenario_mean", "cvar_lam0.25")]
print("\ndifference in capture (points), 95% interval, share of samples where A > B")
for a, b in pairs:
    if a not in cols or b not in cols:
        continue
    d = cap[:, cols.index(a)] - cap[:, cols.index(b)]
    point = 100 * (res[a].sum() - res[b].sum()) / res["perfect"].sum()
    lo, hi = ci(d)
    print(f"  {a} - {b}: {point:+.2f}  [{lo:+.2f}, {hi:+.2f}]  P(A>B) = {np.mean(d > 0):.3f}")

# concentration: how much of each gap comes from the 10 best perfect-foresight days
top = res["perfect"].nlargest(10).index
print("\nshare of perfect-foresight revenue on the 10 best days: "
      f"{100 * res.loc[top, 'perfect'].sum() / res['perfect'].sum():.1f}%")
for a, b in [p for p in pairs if p[0] in cols and p[1] in cols][:3]:
    gap = res[a].sum() - res[b].sum()
    gap_top = res.loc[top, a].sum() - res.loc[top, b].sum()
    print(f"  {a} - {b}: {100 * gap_top / gap:.0f}% of the revenue gap comes from those 10 days")
