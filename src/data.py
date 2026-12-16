"""Load ERCOT historical hub/load-zone prices into an hourly price series.

Expected inputs are the ERCOT MIS annual archives:
  NP4-180-ER  Historical DAM Load Zone and Hub Prices   (hourly)
  NP6-785-ER  Historical RTM Load Zone and Hub Prices   (15-minute)

Each archive is a .zip holding one .xlsx workbook with one sheet per month.
You can pass the .zip, the extracted .xlsx, or a folder containing either.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def _find_col(df: pd.DataFrame, *candidates: str) -> str:
    """Return the first column whose normalized name matches a candidate."""
    norm = {c.lower().replace(" ", "").replace("_", ""): c for c in df.columns}
    for cand in candidates:
        key = cand.lower().replace(" ", "").replace("_", "")
        if key in norm:
            return norm[key]
    raise KeyError(f"none of {candidates} in columns {list(df.columns)}")


def _read_workbooks(path: Path) -> pd.DataFrame:
    """Read every sheet of every ERCOT workbook found at `path`."""
    files: list[Path] = []
    if path.is_dir():
        files = sorted(list(path.glob("*.zip")) + list(path.glob("*.xlsx")))
    else:
        files = [path]

    frames = []
    for f in files:
        if f.suffix == ".zip":
            with zipfile.ZipFile(f) as z:
                for name in z.namelist():
                    if name.lower().endswith((".xlsx", ".xls")):
                        with z.open(name) as fh:
                            sheets = pd.read_excel(fh, sheet_name=None)
                            frames.extend(sheets.values())
        elif f.suffix in (".xlsx", ".xls"):
            frames.extend(pd.read_excel(f, sheet_name=None).values())
    if not frames:
        raise FileNotFoundError(f"no ERCOT workbooks found at {path}")
    return pd.concat(frames, ignore_index=True)


def _hour_ending_to_start(date: pd.Series, hour_ending: pd.Series) -> pd.Series:
    """ERCOT reports 'Hour Ending' 01:00..24:00; convert to interval-start timestamps."""
    he = hour_ending.astype(str).str.slice(0, 2).astype(int)
    return pd.to_datetime(date) + pd.to_timedelta(he - 1, unit="h")


def load_dam(path: str | Path, settlement_point: str = "HB_HOUSTON") -> pd.Series:
    """Hourly day-ahead settlement point prices ($/MWh), indexed by interval start (local clock time).

    `path` can be the raw archives or a DuckDB file built by run_sql.py.
    """
    if Path(path).suffix == ".duckdb":
        from .db import read_prices

        return _regularize(read_prices(path, settlement_point), "dam_price")
    raw = _read_workbooks(Path(path))
    sp = _find_col(raw, "Settlement Point", "SettlementPoint", "Settlement Point Name")
    raw = raw[raw[sp] == settlement_point].copy()
    date = _find_col(raw, "Delivery Date")
    he = _find_col(raw, "Hour Ending")
    price = _find_col(raw, "Settlement Point Price")
    raw["ts"] = _hour_ending_to_start(raw[date], raw[he])
    # DST fall-back produces a repeated hour; average it so the series stays on a 24-hour clock.
    s = raw.groupby("ts")[price].mean().sort_index()
    return _regularize(s, "dam_price")


def load_rtm_hourly(path: str | Path, settlement_point: str = "HB_HOUSTON") -> pd.Series:
    """Real-time 15-minute settlement point prices averaged to hourly ($/MWh)."""
    raw = _read_workbooks(Path(path))
    sp = _find_col(raw, "Settlement Point Name", "Settlement Point")
    raw = raw[raw[sp] == settlement_point].copy()
    date = _find_col(raw, "Delivery Date")
    hr = _find_col(raw, "Delivery Hour")
    price = _find_col(raw, "Settlement Point Price")
    raw["ts"] = pd.to_datetime(raw[date]) + pd.to_timedelta(raw[hr].astype(int) - 1, unit="h")
    s = raw.groupby("ts")[price].mean().sort_index()
    return _regularize(s, "rtm_price")


def _regularize(s: pd.Series, name: str) -> pd.Series:
    """Put the series on a complete hourly index; fill the spring-forward gap by interpolation."""
    idx = pd.date_range(s.index.min().normalize(), s.index.max().normalize() + pd.Timedelta(hours=23), freq="h")
    s = s.reindex(idx).interpolate(limit=2)
    s.name = name
    return s


def synthetic_prices(start: str = "2023-01-01", years: int = 3, seed: int = 0) -> pd.Series:
    """ERCOT-like hourly prices for testing the pipeline before real data is available.

    Midday solar depression, evening peak, summer scarcity spikes and occasional negative prices.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=24 * 365 * years, freq="h")
    h = idx.hour.to_numpy()
    doy = idx.dayofyear.to_numpy()
    summer = np.exp(-((doy - 210) / 45.0) ** 2)
    base = 30 + 15 * summer
    evening = 35 * np.exp(-((h - 19) / 2.0) ** 2) * (1 + 2 * summer)
    solar = -18 * np.exp(-((h - 13) / 3.0) ** 2) * (0.6 + 0.4 * summer)
    daily_level = np.repeat(rng.normal(0, 8, size=len(idx) // 24 + 1), 24)[: len(idx)]
    noise = rng.normal(0, 6, size=len(idx))
    spikes = (rng.random(len(idx)) < 0.003 * (1 + 4 * summer)) * rng.exponential(400, size=len(idx))
    spikes *= (h >= 16) & (h <= 21)
    p = base + evening + solar + daily_level + noise + spikes
    p = np.where(rng.random(len(idx)) < 0.01 * ((h >= 10) & (h <= 15)), rng.uniform(-20, 0, len(idx)), p)
    return pd.Series(p, index=idx, name="dam_price")
