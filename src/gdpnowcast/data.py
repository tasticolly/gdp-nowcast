"""Downloading FRED series through the public CSV endpoint.

We deliberately use https://fred.stlouisfed.org/graph/fredgraph.csv, which
needs no API key. Anybody can therefore rerun this repository without
registering anywhere. The cost of this is that we only get the current
vintage of every series, which is discussed in the report.
"""
from __future__ import annotations

import io
import time
from pathlib import Path

import pandas as pd
import requests

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"
CACHE = Path(__file__).resolve().parents[2] / "data_cache"


def fetch(fred_id: str, use_cache: bool = True) -> pd.Series:
    """Return one FRED series as a pandas Series indexed by observation date."""
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{fred_id}.csv"

    if use_cache and path.exists():
        raw = path.read_text()
    else:
        for attempt in range(3):
            try:
                resp = requests.get(
                    FRED_CSV,
                    params={"id": fred_id, "cosd": "1900-01-01"},
                    timeout=60,
                )
                resp.raise_for_status()
                raw = resp.text
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
        if not raw.lstrip().startswith("observation_date"):
            raise ValueError(f"{fred_id}: unexpected answer from FRED, not a csv")
        path.write_text(raw)

    frame = pd.read_csv(io.StringIO(raw), parse_dates=["observation_date"]).set_index("observation_date")
    col = frame.columns[0]
    out = pd.to_numeric(frame[col], errors="coerce").dropna()  # FRED writes gaps as "."
    out.name = fred_id
    return out


def to_monthly(series: pd.Series, freq: str) -> pd.Series:
    """Daily or weekly -> monthly average.

    An average and not an end-of-month value, because GDP is a flow over the
    period rather than a snapshot at its end.
    """
    if freq == "M":
        out = series.copy()
    elif freq in ("W", "D"):
        out = series.resample("MS").mean()
    else:
        raise ValueError(f"unknown frequency {freq}")
    out.index = out.index.to_period("M").to_timestamp()
    return out.dropna()
