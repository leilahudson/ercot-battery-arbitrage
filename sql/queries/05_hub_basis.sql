-- Monthly basis of each hub against Houston (hub price minus Houston price), and how often it
-- is large. West Texas basis reflects wind-driven congestion on lines heading east.
WITH wide AS (
    PIVOT (SELECT ts, settlement_point, price FROM hub_prices_hourly
           WHERE settlement_point IN ('HB_HOUSTON', 'HB_NORTH', 'HB_SOUTH', 'HB_WEST'))
    ON settlement_point USING FIRST(price)
)
SELECT
    date_trunc('month', ts)::DATE                                   AS month,
    ROUND(AVG(HB_WEST  - HB_HOUSTON), 2)                            AS west_basis,
    ROUND(AVG(HB_NORTH - HB_HOUSTON), 2)                            AS north_basis,
    ROUND(AVG(HB_SOUTH - HB_HOUSTON), 2)                            AS south_basis,
    ROUND(100.0 * AVG(CASE WHEN ABS(HB_WEST - HB_HOUSTON) > 10 THEN 1 ELSE 0 END), 1)
                                                                    AS pct_hours_west_gap_over_10
FROM wide
GROUP BY month
ORDER BY month;
