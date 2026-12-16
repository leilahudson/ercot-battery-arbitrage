"""Checks for the battery LP and the DuckDB data layer.

    pytest -q

The database tests run only if ercot.duckdb has been built (python run_sql.py --build).
"""
from pathlib import Path

import numpy as np
import pytest

from src.battery import Battery, schedule_day, settle

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "ercot.duckdb"
needs_db = pytest.mark.skipif(not DB.exists(), reason="ercot.duckdb not built")


def test_lp_buys_low_sells_high():
    prices = np.full(24, 30.0)
    prices[2:4] = 5.0      # cheap night hours
    prices[18:20] = 150.0  # evening peak
    b = Battery()
    sch = schedule_day(prices, b)
    assert sch["charge"][2:4].sum() > 100
    assert sch["discharge"][18:20].sum() > 100
    assert settle(sch, prices, b) > 0


def test_lp_respects_limits():
    rng = np.random.default_rng(0)
    b = Battery()
    sch = schedule_day(rng.normal(40, 30, 24), b)
    tol = 1e-6
    assert sch["charge"].max() <= b.power_mw + tol
    assert sch["discharge"].max() <= b.power_mw + tol
    assert sch["soc"].min() >= b.soc_min_frac * b.energy_mwh - tol
    assert sch["soc"].max() <= b.soc_max_frac * b.energy_mwh + tol
    assert abs(sch["soc"][-1] - b.soc_init_frac * b.energy_mwh) < 1e-4


def test_flat_prices_do_nothing():
    # With flat prices, cycling only loses energy and pays the cycle cost.
    b = Battery()
    sch = schedule_day(np.full(24, 40.0), b)
    assert settle(sch, np.full(24, 40.0), b) == pytest.approx(0.0, abs=1e-6)


@needs_db
def test_db_prices_match_raw_archives():
    from src.data import load_dam

    if not any((ROOT / "data").glob("*.zip")):
        pytest.skip("raw archives not present")
    a = load_dam(ROOT / "data", "HB_HOUSTON")
    b = load_dam(DB, "HB_HOUSTON")
    assert a.index.equals(b.index)
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), equal_nan=True)


@needs_db
def test_db_has_24_hours_per_day():
    from src.db import connect

    with connect(DB, read_only=True) as con:
        bad = con.execute("""
            SELECT CAST(ts AS DATE) AS day, COUNT(*) AS n
            FROM hub_prices_hourly
            WHERE settlement_point = 'HB_HOUSTON'
            GROUP BY day
            HAVING COUNT(*) NOT IN (23, 24)   -- 23 on DST spring-forward day
        """).fetchall()
    assert bad == []
