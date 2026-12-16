"""Build the ERCOT DuckDB database and run the SQL analyses.

    python run_sql.py --build                  # load archives + backtest output into ercot.duckdb
    python run_sql.py                          # run every query in sql/queries/ against it

Each query's result is saved to results/sql/<query name>.csv. After building, the backtests
can read from the database too:

    python run.py --data ercot.duckdb
    python run_advanced.py --data ercot.duckdb --fund ercot.duckdb
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.db import build, connect

ROOT = Path(__file__).resolve().parent


def run_queries(db_path: Path, out_dir: Path, only: str | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {r[0] for r in connect(db_path, read_only=True).execute("SHOW TABLES").fetchall()}
    pd.set_option("display.width", 160)
    with connect(db_path, read_only=True) as con:
        for f in sorted((ROOT / "sql" / "queries").glob("*.sql")):
            if only and only not in f.stem:
                continue
            sql = f.read_text()
            if "backtest_daily" in sql and "backtest_daily" not in tables:
                print(f"skip {f.stem}: backtest_daily not loaded (run a backtest, then --build)")
                continue
            df = con.execute(sql).df()
            df.to_csv(out_dir / f"{f.stem}.csv", index=False)
            print(f"\n== {f.stem}  ({len(df)} rows) ==")
            print(df.head(8).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path("ercot.duckdb"))
    ap.add_argument("--build", action="store_true", help="(re)build the database from the raw files")
    ap.add_argument("--data", type=Path, default=Path("data"), help="DAM price archives")
    ap.add_argument("--fund", type=Path, default=Path("fund"), help="Native_Load and fuel mix files")
    ap.add_argument("--backtest", type=Path, default=Path("results/improved_daily_revenue.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/sql"))
    ap.add_argument("--only", default=None, help="run only queries whose name contains this text")
    args = ap.parse_args()

    if args.build:
        build(args.db, args.data, args.fund if args.fund.exists() else None, args.backtest)
    run_queries(args.db, args.out, args.only)


if __name__ == "__main__":
    main()
