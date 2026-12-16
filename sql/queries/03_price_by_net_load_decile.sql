-- How the Houston DAM price depends on net load (load minus wind and solar).
-- Hours are split into ten equal-count buckets by net load.
WITH joined AS (
    SELECT p.price, f.net_load_mw
    FROM hub_prices_hourly p
    JOIN fundamentals_hourly f USING (ts)
    WHERE p.settlement_point = 'HB_HOUSTON'
      AND f.net_load_mw IS NOT NULL
),
bucketed AS (
    SELECT *, NTILE(10) OVER (ORDER BY net_load_mw) AS decile
    FROM joined
)
SELECT
    decile,
    COUNT(*)                                        AS hours,
    ROUND(MIN(net_load_mw))                         AS net_load_min_mw,
    ROUND(MAX(net_load_mw))                         AS net_load_max_mw,
    ROUND(AVG(price), 2)                            AS avg_price,
    ROUND(MEDIAN(price), 2)                         AS median_price,
    ROUND(QUANTILE_CONT(price, 0.95), 2)            AS p95_price
FROM bucketed
GROUP BY decile
ORDER BY decile;
