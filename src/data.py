"""Loading and preparing the WHO COVID-19 data for Ghana."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "who_ghana_daily.csv"


def load_ghana(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    """Read a WHO daily CSV, keep Country_code == 'GH', sort and de-duplicate by date."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df[df["Country_code"].astype(str) == "GH"].copy()
    df["Date_reported"] = pd.to_datetime(df["Date_reported"])
    df = df.sort_values("Date_reported").drop_duplicates("Date_reported")
    return df.reset_index(drop=True)


def to_weekly(df: pd.DataFrame) -> pd.Series:
    """Aggregate daily New_cases to weekly totals (weeks ending Sunday).

    WHO leaves New_cases blank on days with no report, and reports weekly for
    most of the later period. Summing to weeks removes that artefact; blank days
    count as zero (the cumulative total is preserved). A trailing incomplete
    week is dropped.
    """
    s = df.set_index("Date_reported")["New_cases"].astype(float).fillna(0.0)
    s = s.clip(lower=0.0)  # negative values are data revisions; none in the current file
    weekly = s.resample("W-SUN").sum()
    last_day = s.index.max()
    if last_day.dayofweek != 6:  # last week not complete
        weekly = weekly.iloc[:-1]
    weekly.name = "weekly_cases"
    weekly.index.name = "week_ending"
    return weekly
