-- The three highest-priced Houston hub hours in each month, with the system conditions at the time.
WITH ranked AS (
    SELECT
        p.ts,
        p.price,
        f.load_mw,
        f.wind_mw,
        f.solar_mw,
        f.net_load_mw,
        ROW_NUMBER() OVER (PARTITION BY date_trunc('month', p.ts) ORDER BY p.price DESC) AS rank_in_month
    FROM hub_prices_hourly p
    LEFT JOIN fundamentals_hourly f USING (ts)
    WHERE p.settlement_point = 'HB_HOUSTON'
)
SELECT
    date_trunc('month', ts)::DATE AS month,
    rank_in_month,
    ts,
    ROUND(price, 2)       AS price,
    ROUND(load_mw)        AS load_mw,
    ROUND(net_load_mw)    AS net_load_mw,
    ROUND(wind_mw)        AS wind_mw,
    ROUND(solar_mw)       AS solar_mw
FROM ranked
WHERE rank_in_month <= 3
ORDER BY month, rank_in_month;
