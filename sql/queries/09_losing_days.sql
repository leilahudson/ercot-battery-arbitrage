-- Days on which each strategy lost money, and the size of the worst loss.
SELECT
    strategy,
    COUNT(*)                                     AS days,
    COUNT(*) FILTER (WHERE revenue < 0)          AS losing_days,
    ROUND(MIN(revenue))                          AS worst_day,
    ROUND(SUM(revenue) FILTER (WHERE revenue < 0)) AS total_losses
FROM backtest_daily
WHERE strategy <> 'perfect'
GROUP BY strategy
ORDER BY losing_days;
