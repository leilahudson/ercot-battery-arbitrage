-- How well does a simple rule of thumb match the LP?
-- Heuristic: charge 100 MW in the two cheapest hours, discharge in the two most expensive,
-- with 93% efficiency each way, ignoring hour order and the state-of-charge limits.
-- Compared against the perfect-foresight LP revenue from the backtest, by month. The heuristic
-- overstates value because it skips the 180 MWh usable-energy limit, the order of hours and the
-- cycle cost, which is the reason to schedule with an LP.
WITH ranked AS (
    SELECT
        CAST(ts AS DATE) AS day,
        price,
        ROW_NUMBER() OVER (PARTITION BY CAST(ts AS DATE) ORDER BY price ASC)  AS cheap_rank,
        ROW_NUMBER() OVER (PARTITION BY CAST(ts AS DATE) ORDER BY price DESC) AS dear_rank
    FROM hub_prices_hourly
    WHERE settlement_point = 'HB_HOUSTON'
),
heuristic AS (
    SELECT
        day,
        100 * (0.93 * 0.93 * SUM(price) FILTER (WHERE dear_rank <= 2)
               - SUM(price) FILTER (WHERE cheap_rank <= 2)) AS heuristic_revenue
    FROM ranked
    GROUP BY day
)
SELECT
    date_trunc('month', h.day)::DATE                      AS month,
    ROUND(SUM(h.heuristic_revenue))                       AS heuristic_revenue,
    ROUND(SUM(b.revenue))                                 AS lp_perfect_revenue,
    ROUND(100 * SUM(h.heuristic_revenue) / SUM(b.revenue), 1) AS heuristic_pct_of_lp
FROM heuristic h
JOIN backtest_daily b ON b.day = h.day AND b.strategy = 'perfect'
GROUP BY month
ORDER BY month;
