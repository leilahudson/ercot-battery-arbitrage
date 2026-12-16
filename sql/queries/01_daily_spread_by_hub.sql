-- Average daily max-min DAM price spread by hub and month.
-- A battery earns money from intraday price shape, so this is a quick read on where and when
-- that shape is largest.
WITH daily AS (
    SELECT
        settlement_point,
        CAST(ts AS DATE)          AS day,
        MAX(price) - MIN(price)   AS spread
    FROM hub_prices_hourly
    WHERE settlement_point IN ('HB_HOUSTON', 'HB_NORTH', 'HB_SOUTH', 'HB_WEST', 'HB_PAN')
    GROUP BY settlement_point, CAST(ts AS DATE)
)
SELECT
    date_trunc('month', day)::DATE      AS month,
    settlement_point,
    ROUND(AVG(spread), 2)               AS avg_spread,
    ROUND(MEDIAN(spread), 2)            AS median_spread,
    ROUND(MAX(spread), 2)               AS max_spread
FROM daily
GROUP BY month, settlement_point
ORDER BY month, settlement_point;
