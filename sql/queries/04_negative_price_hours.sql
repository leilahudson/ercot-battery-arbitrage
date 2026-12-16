-- Negative-price hours at the West hub by year and hour of day, with average solar output.
-- West Texas sees far more negative prices than Houston because of wind and solar behind
-- export constraints. Midday negatives that grow with solar are cheap charging hours.
SELECT
    year(p.ts)                                       AS year,
    hour(p.ts)                                       AS hour_start,
    COUNT(*) FILTER (WHERE p.price < 0)              AS negative_hours,
    ROUND(100.0 * AVG(CASE WHEN p.price < 0 THEN 1 ELSE 0 END), 1) AS pct_negative,
    ROUND(AVG(f.solar_mw))                           AS avg_solar_mw
FROM hub_prices_hourly p
LEFT JOIN fundamentals_hourly f USING (ts)
WHERE p.settlement_point = 'HB_WEST'
GROUP BY year, hour_start
HAVING COUNT(*) FILTER (WHERE p.price < 0) > 0
ORDER BY year, hour_start;
