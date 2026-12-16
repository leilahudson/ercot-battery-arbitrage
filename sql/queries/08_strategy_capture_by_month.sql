-- Monthly revenue and capture rate (share of perfect-foresight revenue) for each strategy,
-- ranked within each month.
WITH monthly AS (
    SELECT date_trunc('month', day)::DATE AS month, strategy, SUM(revenue) AS revenue
    FROM backtest_daily
    GROUP BY month, strategy
),
with_perfect AS (
    SELECT m.*, p.revenue AS perfect_revenue
    FROM monthly m
    JOIN monthly p ON p.month = m.month AND p.strategy = 'perfect'
    WHERE m.strategy <> 'perfect'
)
SELECT
    month,
    strategy,
    ROUND(revenue)                                   AS revenue,
    ROUND(100 * revenue / perfect_revenue, 1)        AS capture_pct,
    RANK() OVER (PARTITION BY month ORDER BY revenue DESC) AS rank_in_month
FROM with_perfect
ORDER BY month, rank_in_month;
