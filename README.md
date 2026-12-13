# ERCOT battery arbitrage: forecasting, decision-focused learning and risk

How much of a battery's best-case day-ahead arbitrage revenue can a forecast capture, and
does training the forecast on revenue instead of price error, or scheduling against price
uncertainty, capture more?

A 100 MW / 200 MWh battery at ERCOT's Houston hub (HB_HOUSTON) commits a daily schedule in
the day-ahead market. Each day a linear program picks the schedule from a forecast, and the
schedule is paid at the prices that actually cleared. Revenue is compared with the schedule
built on realized prices (perfect foresight). Test period January 1, 2025 to December 5, 2026
(704 days), walk-forward with monthly retraining and no lookahead.

## Results

Perfect-foresight revenue is $4.95M ($25.6/kW-yr). Capture is strategy revenue divided by
that. Intervals are 95% paired moving-block bootstrap intervals (7-day blocks, 5,000 samples).

| Strategy | Capture | 95% interval | Losing days | Worst 5% day ($k) | Price MAE ($/MWh) |
| --- | --- | --- | --- | --- | --- |
| Gradient boosting (price features) | 78.0% | 73.9 to 82.0 | 38 | -0.11 | 9.5 |
| Boosting + SPO+ layer, early-stopped | 77.1% | 70.8 to 82.4 | 41 | -0.19 | 17.0 |
| Boosting + SPO+ layer | 76.5% | 69.6 to 82.5 | 46 | -0.22 | 28.6 |
| Scenario mean (quantiles + copula) | 75.6% | 65.6 to 83.2 | 48 | -0.23 | |
| CVaR schedule, lambda = 0.5 | 75.0% | 67.1 to 81.6 | 30 | 0.00 | |
| Boosting + MSE layer | 74.1% | 69.4 to 78.6 | 59 | -0.54 | 10.4 |
| Naive (tomorrow repeats today) | 69.0% | 59.5 to 77.1 | 56 | -0.63 | 11.6 |
| CVaR schedule, lambda = 0.9 | 60.1% | 49.5 to 69.2 | 16 | 0.00 | |

Findings
- **Boosting beats naive by 8.9 points** (95% interval +4.3 to +15.2). About half of that gap
  comes from the 10 highest-revenue days, which hold 17% of perfect-foresight revenue.
- **Decision-focused training beats MSE within the same model class, twice, but not
  significantly.** SPO+ beat MSE by +1.5 points with a linear model (interval -4.1 to +6.2)
  and by +2.4 points as a layer on boosting (-1.3 to +5.8, positive in 91% of resamples),
  each time with much worse price MAE. Neither correction layer beat plain boosting. Early
  stopping on held-out revenue kept the SPO+ layer within 0.9 points of boosting.
- **Risk reduction is close to free at lambda = 0.5.** Against the scenario-mean schedule the
  CVaR schedule gives up 0.6 points of capture (-1.8 to +2.8) while cutting losing days from
  48 to 30 and bringing the 5th-percentile day to break-even. Past lambda = 0.5 the cost rises
  steeply (`results/risk_return_frontier.png`).
- **Raw quantiles were overconfident and recalibration fixes it.** Nominal 50/90/96% intervals
  covered 43.8/82.3/91.2% of prices. Recalibrating levels on the trailing year of PITs gives
  52.3/91.0/96.6%.
- **Load, wind and solar lagged 48 hours did not help** (first round, 74.6% vs. 77.3%), likely
  because two-day-old fundamentals say little about tomorrow's shape.

## Method

**Battery LP** (`src/battery.py`). Maximize sum_t p_t (d_t - c_t) - k sum_t d_t subject to
s_t = s_{t-1} + eta_c c_t - d_t / eta_d, 0 <= c_t, d_t <= 100 MW, 10 <= s_t <= 190 MWh and
s_0 = s_24 = 100 MWh, with eta_c = eta_d = 0.93 and k = $5/MWh. HiGHS via scipy, about 2 ms.

**Forecasts.** Every feature is known at the 10:00 D-1 bid deadline (price lags >= 24 h).
- `src/forecast.py` gradient boosting (absolute-error loss) on price lags and calendar.
- `src/dfl.py` linear model trained by ridge (MSE) or SPO+ (Elmachtoub and Grigas, 2022).
  The SPO+ subgradient is 2 (x_tilde - x*), with x_tilde the schedule at 2 p_hat - p.
- `src/stacked.py` a linear correction on top of out-of-sample boosting, trained by MSE or
  SPO+, with an early-stopped variant that holds out the last 60 training days.
- `src/stochastic.py` nine quantile models, joint 24-hour scenarios from an empirical copula of
  past PIT vectors, and a CVaR LP maximizing (1 - lambda) E[R] + lambda CVaR_10%(R).
- `src/calibration.py` quantile recalibration on trailing PITs (Kuleshov et al., 2018).
- `src/fundamentals.py` ERCOT load, wind and solar, lagged 48 hours.

## Limitations

Price taker; fixed self-schedule rather than bid curves; day-ahead energy only (no ancillary
services or real time, both larger since RTC+B went live December 5, 2025); hub rather than
node; daily state-of-charge reset.

## Run it

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run.py --data data --test-start 2025-01-01                       # baseline
python run_advanced.py --data data --fund fund --test-start 2025-01-01  # first round
python run_improvements.py --data data --test-start 2025-01-01          # second round
python analysis/bootstrap.py results/improved_daily_revenue.csv         # confidence intervals
```

Data: ERCOT MIS Historical DAM Load Zone and Hub Prices (NP4-180-ER) in `data/`; ERCOT
Hourly Load Data Archives and Fuel Mix Report in `fund/`.
