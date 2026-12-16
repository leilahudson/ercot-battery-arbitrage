-- Schema for the ERCOT analysis database (DuckDB).
-- Raw tables keep the archives' own grain; views put everything on one hourly clock.

CREATE OR REPLACE TABLE dam_prices (
    delivery_date    DATE      NOT NULL,
    hour_ending      SMALLINT  NOT NULL,   -- 1..24, as ERCOT reports it
    repeated_hour    BOOLEAN   NOT NULL,   -- true for the second 01:00 hour on DST fall-back day
    ts               TIMESTAMP NOT NULL,   -- interval start, local clock time
    settlement_point VARCHAR   NOT NULL,   -- hubs (HB_*) and load zones (LZ_*)
    price            DOUBLE    NOT NULL,   -- $/MWh
    PRIMARY KEY (ts, settlement_point, repeated_hour)
);

CREATE OR REPLACE TABLE system_load (
    ts      TIMESTAMP PRIMARY KEY,         -- hour start
    load_mw DOUBLE                         -- ERCOT total native load
);

CREATE OR REPLACE TABLE gen_by_fuel (
    ts   TIMESTAMP NOT NULL,               -- hour start
    fuel VARCHAR   NOT NULL,
    mw   DOUBLE,                           -- hourly average MW
    PRIMARY KEY (ts, fuel)
);

-- One price per hour and settlement point. The repeated DST hour is averaged,
-- which matches what the Python backtest has always done.
CREATE OR REPLACE VIEW hub_prices_hourly AS
SELECT ts, settlement_point, AVG(price) AS price
FROM dam_prices
GROUP BY ts, settlement_point;

-- Load, wind, solar and net load side by side.
CREATE OR REPLACE VIEW fundamentals_hourly AS
SELECT
    l.ts,
    l.load_mw,
    w.mw AS wind_mw,
    s.mw AS solar_mw,
    l.load_mw - w.mw - s.mw AS net_load_mw
FROM system_load l
LEFT JOIN gen_by_fuel w ON w.ts = l.ts AND w.fuel = 'Wind'
LEFT JOIN gen_by_fuel s ON s.ts = l.ts AND s.fuel = 'Solar';
