"""Hourly ERCOT system load, wind and solar from the public annual archives.

  Native_Load_<year>.zip     Hourly Load Data Archives, MW by weather zone and ERCOT total
  IntGenbyFuel<year>.xlsx    Fuel Mix Report, MWh per 15-minute interval by fuel, one sheet per month

Timing matters. ERCOT's day-ahead market for day D closes about 10:00 on D-1, so a bidder
has not yet seen most of D-1's actual load, wind or solar. The features built from these
series are therefore lagged at least 48 hours (day D-2 is the last complete day known).
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd


def _excel_sources(folder: Path, stem: str):
    """Yield open file handles for every workbook whose name contains `stem`, zipped or not."""
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() == ".zip":
            with zipfile.ZipFile(f) as z:
                for name in z.namelist():
                    if stem.lower() in name.lower() and name.lower().endswith((".xlsx", ".xls")):
                        yield name, io.BytesIO(z.read(name))
        elif stem.lower() in f.name.lower() and f.suffix.lower() in (".xlsx", ".xls"):
            yield f.name, io.BytesIO(f.read_bytes())


def load_system_load(folder: str | Path) -> pd.Series:
    """ERCOT total native load, MW, indexed by hour start."""
    frames = []
    for _, data in _excel_sources(Path(folder), "Native_Load"):
        df = pd.read_excel(data)
        he = df.columns[0]
        txt = df[he].astype(str).str.strip()
        date = pd.to_datetime(txt.str.slice(0, 10), format="%m/%d/%Y")
        hour = txt.str.slice(11, 13).astype(int)
        frames.append(pd.Series(df["ERCOT"].to_numpy(), index=date + pd.to_timedelta(hour - 1, unit="h")))
    s = pd.concat(frames)
    return s.groupby(level=0).mean().sort_index().rename("load_mw")


def load_fuel_mix(folder: str | Path, years: range) -> pd.DataFrame:
    """Hourly average MW of wind and solar."""
    out = []
    for name, data in _excel_sources(Path(folder), "IntGenbyFuel"):
        if not any(str(y) in name for y in years):
            continue
        sheets = pd.read_excel(data, sheet_name=None)
        for sheet, df in sheets.items():
            if "Fuel" not in df.columns or "Date" not in df.columns:
                continue
            df = df[df["Fuel"].isin(["Wind", "Solar"])]
            interval_cols = [c for c in df.columns if isinstance(c, str) and ":" in c]
            long = df.melt(id_vars=["Date", "Fuel"], value_vars=interval_cols, var_name="end", value_name="mwh")
            hh = long["end"].str.extract(r"(\d+):(\d+)").astype(int)
            end = pd.to_datetime(long["Date"]) + pd.to_timedelta(hh[0] * 60 + hh[1], unit="min")
            long["hour"] = (end - pd.Timedelta("15min")).dt.floor("h")
            out.append(long[["hour", "Fuel", "mwh"]].dropna(subset=["mwh"]))
    # Average MW = mean of the 15-minute MWh values x 4, pooled across sheets. Summing within each
    # monthly sheet first (the old approach) halved the last hour of each month, whose intervals are
    # split across two sheets, and doubled the repeated hour on DST fall-back day.
    s = 4 * pd.concat(out).groupby(["hour", "Fuel"])["mwh"].mean()
    wide = s.unstack("Fuel")
    return wide.rename(columns={"Wind": "wind_mw", "Solar": "solar_mw"}).sort_index()


def fundamentals(folder: str | Path, years: range = range(2023, 2027)) -> pd.DataFrame:
    """Hourly load, wind, solar and net load, from the raw archives or a DuckDB file."""
    if Path(folder).suffix == ".duckdb":
        from .db import read_fundamentals

        return read_fundamentals(folder)
    load = load_system_load(folder)
    mix = load_fuel_mix(folder, years)
    df = pd.concat([load, mix], axis=1)
    df["net_load_mw"] = df["load_mw"] - df["wind_mw"] - df["solar_mw"]
    return df


def fundamental_features(fund: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Features known at bid time for each target hour: same hour two days back, and D-2 daily stats."""
    f = fund.reindex(fund.index.union(index))
    out = pd.DataFrame(index=f.index)
    for col in ["load_mw", "wind_mw", "solar_mw", "net_load_mw"]:
        out[f"{col}_lag48"] = f[col].shift(48)
    day = f.index.normalize()
    daily = f.groupby(day).agg(
        net_load_max=("net_load_mw", "max"), net_load_min=("net_load_mw", "min"),
        wind_mean=("wind_mw", "mean"), solar_max=("solar_mw", "max"), load_max=("load_mw", "max"),
    )
    d2 = daily.shift(2).reindex(day)
    d2.index = f.index
    out = pd.concat([out, d2.add_prefix("d2_")], axis=1)
    return out.reindex(index)
