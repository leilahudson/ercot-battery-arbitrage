"""Build a DuckDB database from the raw ERCOT archives and the backtest output.

Tables (see sql/schema.sql):
  dam_prices      hourly DAM prices for every hub and load zone
  system_load     hourly ERCOT native load
  gen_by_fuel     hourly average MW by fuel type
  backtest_daily  daily revenue per strategy, unpivoted from the backtest CSV

Parsing the Excel archives stays in Python. Everything after that, including all of the
analysis in sql/queries/, is SQL.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .data import _find_col, _read_workbooks
from .fundamentals import _excel_sources

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "sql" / "schema.sql"


def connect(db_path: str | Path, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(db_path), read_only=read_only)


def _dam_frame(data_dir: Path) -> pd.DataFrame:
    raw = _read_workbooks(data_dir)
    date = _find_col(raw, "Delivery Date")
    he = _find_col(raw, "Hour Ending")
    rep = _find_col(raw, "Repeated Hour Flag", "DSTFlag")
    sp = _find_col(raw, "Settlement Point", "Settlement Point Name")
    price = _find_col(raw, "Settlement Point Price")
    out = pd.DataFrame({
        "delivery_date": pd.to_datetime(raw[date]).dt.date,
        "hour_ending": raw[he].astype(str).str.slice(0, 2).astype(int),
        "repeated_hour": raw[rep].astype(str).str.upper().eq("Y"),
        "settlement_point": raw[sp].astype(str),
        "price": raw[price].astype(float),
    })
    out["ts"] = pd.to_datetime(out["delivery_date"]) + pd.to_timedelta(out["hour_ending"] - 1, unit="h")
    # The archives overlap at year boundaries; keep one copy of each row.
    return out.drop_duplicates(["ts", "settlement_point", "repeated_hour"])


def _load_frame(fund_dir: Path) -> pd.DataFrame:
    frames = []
    for _, data in _excel_sources(fund_dir, "Native_Load"):
        df = pd.read_excel(data)
        txt = df[df.columns[0]].astype(str).str.strip()
        date = pd.to_datetime(txt.str.slice(0, 10), format="%m/%d/%Y")
        hour = txt.str.slice(11, 13).astype(int)
        frames.append(pd.DataFrame({"ts": date + pd.to_timedelta(hour - 1, unit="h"), "load_mw": df["ERCOT"].to_numpy()}))
    df = pd.concat(frames)
    return df.groupby("ts", as_index=False)["load_mw"].mean()


def _fuel_frame(fund_dir: Path, years: range) -> pd.DataFrame:
    out = []
    for name, data in _excel_sources(fund_dir, "IntGenbyFuel"):
        if not any(str(y) in name for y in years):
            continue
        for df in pd.read_excel(data, sheet_name=None).values():
            if "Fuel" not in df.columns or "Date" not in df.columns:
                continue
            cols = [c for c in df.columns if isinstance(c, str) and ":" in c]
            long = df.melt(id_vars=["Date", "Fuel"], value_vars=cols, var_name="end", value_name="mwh").dropna(subset=["mwh"])
            hh = long["end"].str.extract(r"(\d+):(\d+)").astype(int)
            end = pd.to_datetime(long["Date"]) + pd.to_timedelta(hh[0] * 60 + hh[1], unit="min")
            long["ts"] = (end - pd.Timedelta("15min")).dt.floor("h")
            out.append(long[["ts", "Fuel", "mwh"]])
    df = pd.concat(out)
    # Average MW over the hour = mean of the 15-minute MWh values x 4. Using the mean rather than
    # the sum keeps DST days and any missing intervals on the right scale.
    g = df.groupby(["ts", "Fuel"], as_index=False)["mwh"].mean()
    g["mw"] = 4 * g["mwh"]
    return g.rename(columns={"Fuel": "fuel"})[["ts", "fuel", "mw"]]


def build(
    db_path: str | Path,
    data_dir: str | Path,
    fund_dir: str | Path | None = None,
    backtest_csv: str | Path | None = None,
    years: range = range(2023, 2027),
) -> None:
    con = connect(db_path)
    con.execute(SCHEMA.read_text())

    dam = _dam_frame(Path(data_dir))
    con.register("dam_df", dam)
    con.execute("""
        INSERT INTO dam_prices
        SELECT delivery_date, hour_ending, repeated_hour, ts, settlement_point, price FROM dam_df
    """)
    print(f"dam_prices: {len(dam):,} rows")

    if fund_dir is not None:
        load = _load_frame(Path(fund_dir))
        con.register("load_df", load)
        con.execute("INSERT INTO system_load SELECT ts, load_mw FROM load_df")
        fuel = _fuel_frame(Path(fund_dir), years)
        con.register("fuel_df", fuel)
        con.execute("INSERT INTO gen_by_fuel SELECT ts, fuel, mw FROM fuel_df")
        print(f"system_load: {len(load):,} rows, gen_by_fuel: {len(fuel):,} rows")

    if backtest_csv is not None and Path(backtest_csv).exists():
        # Wide CSV (one column per strategy) -> long table, done in SQL.
        con.execute(
            """
            CREATE OR REPLACE TABLE backtest_daily AS
            UNPIVOT (SELECT * FROM read_csv_auto(?))
            ON COLUMNS(* EXCLUDE (day))
            INTO NAME strategy VALUE revenue
            """,
            [str(backtest_csv)],
        )
        n = con.execute("SELECT COUNT(*) FROM backtest_daily").fetchone()[0]
        print(f"backtest_daily: {n:,} rows")
    con.close()


def read_prices(db_path: str | Path, settlement_point: str) -> pd.Series:
    with connect(db_path, read_only=True) as con:
        df = con.execute(
            "SELECT ts, price FROM hub_prices_hourly WHERE settlement_point = ? ORDER BY ts",
            [settlement_point],
        ).df()
    if df.empty:
        raise KeyError(f"no prices for {settlement_point} in {db_path}")
    return df.set_index("ts")["price"]


def read_fundamentals(db_path: str | Path) -> pd.DataFrame:
    with connect(db_path, read_only=True) as con:
        df = con.execute("SELECT * FROM fundamentals_hourly ORDER BY ts").df()
    return df.set_index("ts")
