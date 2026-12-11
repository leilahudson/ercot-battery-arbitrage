# ERCOT battery arbitrage with day-ahead price forecasting

How much of a battery's best-case day-ahead arbitrage revenue can a price forecast capture?

A 100 MW / 200 MWh battery at ERCOT's Houston hub (HB_HOUSTON) bids into the day-ahead
market. Each day it schedules charging and discharging with a linear program against a
price forecast and is paid at the prices that actually clear. Revenue is compared with a
perfect-foresight schedule built on the realized prices.

## Results (test period Jan 1, 2025 to Dec 5, 2026, 704 days)

| Period | Perfect foresight ($/kW-yr) | Naive capture | Forecast capture | Naive MAE ($/MWh) | Forecast MAE ($/MWh) |
| --- | --- | --- | --- | --- | --- |
| All | 25.6 | 69.0% | 76.8% | 11.6 | 9.5 |
| 2025 | 29.2 | 76.9% | 82.5% | 10.5 | 8.9 |
| 2026 | 21.8 | 57.8% | 68.7% | 12.7 | 10.2 |
| Summer (Jun to Sep) | 22.4 | 90.2% | 92.4% | 6.6 | 5.9 |
| Rest of year | 27.4 | 59.9% | 70.0% | 14.2 | 11.5 |

- The gradient-boosted forecast captures 76.8% of perfect-foresight revenue, against 69.0% for
  the naive rule (tomorrow repeats today). That is about $380k more over the test period.
- Most of the gain comes on price-spike days. On the 10 highest-revenue days (17% of
  perfect-foresight revenue) the forecast captures 74% against 50% for naive. On the other
  694 days the two are close (77% vs. 73%).
- Revenue is lumpier outside summer. The late-January 2026 jump in the chart is a single
  winter event that neither forecast anticipated well.

![cumulative revenue](results/cumulative_revenue.png)

## Method

**Battery LP** (`src/battery.py`). For each operating day with hourly prices p_t, choose
charge c_t, discharge d_t and state of charge s_t to maximize
sum_t p_t (d_t - c_t) - k d_t subject to
s_t = s_{t-1} + eta_c c_t - d_t / eta_d, 0 <= c_t, d_t <= 100 MW, 10 <= s_t <= 190 MWh,
and s_0 = s_24 = 100 MWh. One-way efficiencies are 0.93 (about 86% round trip) and k = $5/MWh
is a cycling cost proxy for degradation. Solved with HiGHS through `scipy.optimize.linprog`.
The LP never charged and discharged in the same hour in the test period, so no binary
mode variable was needed.

**Forecasts** (`src/forecast.py`). Bids for day D are due the morning of D-1, so every feature
is lagged at least 24 hours. These are same-hour prices 1, 2, 3, 7 and 14 days back, the
previous day's mean, max, min and standard deviation, a trailing weekly mean, and hour, day of
week and month. The model is scikit-learn's `HistGradientBoostingRegressor` with absolute-error
loss, retrained every 30 days on an expanding window that starts in January 2023. The
baseline is yesterday's price at the same hour.

**Settlement.** Both forecast schedules are settled at realized DAM prices, net of cycling cost.

## Limitations

- Price taker. The battery does not move prices.
- Day-ahead energy only. No real-time deviations and no ancillary services.
- Daily state-of-charge reset, so no energy is carried across days.
- One location (HB_HOUSTON), with no congestion between the hub and an actual node.

Natural next steps are co-optimizing with ancillary services, settling deviations at
real-time prices, adding load and renewable forecasts as features, and quantile forecasts
for risk-aware bidding.

## Beyond point forecasts (`run_advanced.py`)

The baseline above schedules on a point forecast trained to minimize price error. Three
extensions compare what actually matters, the revenue earned from the schedule.

**Decision-focused learning** (`src/dfl.py`). The same linear model class is trained two ways,
by ridge regression on prices (MSE) and by SPO+ (Elmachtoub and Grigas, Management Science
2022), a convex surrogate for the revenue lost by acting on the forecast. A subgradient of
the SPO+ loss with respect to the forecast is 2(x_tilde - x*), where x* is the net schedule
at realized prices and x_tilde is the net schedule at 2 p_hat - p, so each training step is
one LP solve.

**Probabilistic forecasts and risk-aware scheduling** (`src/stochastic.py`). Gradient-boosted
quantile models give nine quantiles per hour. An empirical copula of past probability
integral transforms turns them into joint 24-hour price scenarios. Revenue is linear in
price, so a risk-neutral bidder should schedule on the conditional mean. Models trained on
absolute error estimate the median, which sits below the mean when spikes skew prices. A
CVaR schedule maximizes (1 - lam) E[R] + lam CVaR_10%(R) to trade expected revenue for fewer
bad days.

**Fundamentals** (`src/fundamentals.py`). ERCOT system load, wind and solar from the public
archives. The day-ahead market closes around 10:00 on D-1, before most of D-1 is observed, so
these features use day D-2 and earlier.

## Run it

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# baseline: naive vs gradient boosting
python run.py --data data --hub HB_HOUSTON --test-start 2025-01-01

# full comparison (about 1 to 2 hours on 8 cores; forecasts cache in results/cache/)
python run_advanced.py --data data --fund fund --test-start 2025-01-01
# or on SLURM:
mkdir -p logs && sbatch run_advanced.sbatch

python run.py --synthetic     # pipeline check without real data
```

Data
- `data/` ERCOT MIS, Historical DAM Load Zone and Hub Prices (NP4-180-ER), `DAMLZHBSPP_<year>.zip`, 2023 to 2026
- `fund/` ERCOT Hourly Load Data Archives (`Native_Load_<year>.zip`) and Fuel Mix Report (`IntGenbyFuel<year>.xlsx`, or `FuelMixReport_PreviousYears.zip` for 2023 to 2024)
