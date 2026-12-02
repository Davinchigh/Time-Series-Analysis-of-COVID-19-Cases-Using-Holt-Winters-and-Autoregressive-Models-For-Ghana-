"""Download the official WHO COVID-19 daily data and save the Ghana subset.

Usage: python data/download_who.py   (or: python -m src.run --download)
Source: WHO COVID-19 Dashboard, https://data.who.int/dashboards/covid19/data
"""
from __future__ import annotations

import io
from datetime import date
from pathlib import Path

import pandas as pd
import requests

WHO_URL = "https://srhdpeuwpubsa.blob.core.windows.net/whdh/COVID/WHO-COVID-19-global-daily-data.csv"
OUT = Path(__file__).resolve().parent / "who_ghana_daily.csv"


def download(out: Path = OUT, url: str = WHO_URL) -> Path:
    resp = requests.get(url, timeout=180)
    resp.raise_for_status()
    df = pd.read_csv(io.BytesIO(resp.content), encoding="utf-8-sig")
    gh = df[df["Country_code"] == "GH"].sort_values("Date_reported")
    if gh.empty:
        raise RuntimeError("No rows with Country_code == 'GH' in the WHO file")
    gh.to_csv(out, index=False)
    print(f"Saved {len(gh)} rows ({gh['Date_reported'].min()} to {gh['Date_reported'].max()}) "
          f"to {out} on {date.today().isoformat()}")
    return out


if __name__ == "__main__":
    download()
