-- Houston daily spread with 7-day and 30-day rolling averages (window frames over rows).
WITH daily AS (
    SELECT CAST(ts AS DATE) AS day, MAX(price) - MIN(price) AS spread
    FROM hub_prices_hourly
    WHERE settlement_point = 'HB_HOUSTON'
    GROUP BY day
)
SELECT
    day,
    ROUND(spread, 2) AS spread,
    ROUND(AVG(spread) OVER (ORDER BY day ROWS BETWEEN 6  PRECEDING AND CURRENT ROW), 2) AS spread_7d,
    ROUND(AVG(spread) OVER (ORDER BY day ROWS BETWEEN 29 PRECEDING AND CURRENT ROW), 2) AS spread_30d
FROM daily
ORDER BY day;
