"""Single entry point: python -m src.run [--download]

Loads the WHO Ghana data, aggregates to weekly totals, runs stationarity tests and STL,
rolling-origin cross-validation for every model, writes results/ and figures/, and fits
the final 28-day forecasts.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss

from . import plots
from .cv import rolling_origin_splits
from .data import DEFAULT_PATH, load_ghana, to_weekly
from .metrics import mae, mape, rmse
from .models import MODELS

ROOT = Path(__file__).resolve().parents[1]
HORIZON = 4          # weeks = 28 days
INITIAL = 104        # first training window: two years of weekly data
WAVE_END = pd.Timestamp("2022-12-31")  # folds whose test window starts by here are "wave period"
AR_NAME = "AutoReg (AIC lag)"


def stationarity_table(weekly: pd.Series) -> pd.DataFrame:
    z = np.log1p(weekly)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for label, s in [("log(1+cases)", z), ("first difference", z.diff().dropna())]:
            adf_stat, adf_p = adfuller(s, autolag="AIC")[:2]
            kpss_stat, kpss_p = kpss(s, regression="c", nlags="auto")[:2]
            rows.append({"series": label, "ADF_stat": adf_stat, "ADF_p": adf_p,
                         "KPSS_stat": kpss_stat, "KPSS_p": kpss_p})
    return pd.DataFrame(rows)


def run_cv(weekly: pd.Series) -> pd.DataFrame:
    rows = []
    splits = rolling_origin_splits(len(weekly), INITIAL, HORIZON)
    for name, fn in MODELS.items():
        for k, (tr_end, te_end) in enumerate(splits):
            train, test = weekly.iloc[:tr_end], weekly.iloc[tr_end:te_end]
            try:
                fc = fn(train, HORIZON)
            except Exception as exc:  # a failed fit is reported, not hidden
                print(f"  warning: {name} fold {k} failed: {exc}")
                continue
            for (wk, act), (_, r) in zip(test.items(), fc.iterrows()):
                rows.append({"model": name, "fold": k, "week_ending": wk, "actual": act,
                             "mean": r["mean"], "lo": r["lo"], "hi": r["hi"]})
    return pd.DataFrame(rows)


def summarise(cv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, d in cv.groupby("model", sort=False):
        fold_start = d.groupby("fold")["week_ending"].transform("min")
        scopes = {"all": d, "wave (to 2022-12)": d[fold_start <= WAVE_END],
                  "post-wave (2023+)": d[fold_start > WAVE_END]}
        for scope, s in scopes.items():
            if s.empty:
                continue
            inside = (s["actual"] >= s["lo"]) & (s["actual"] <= s["hi"])
            rows.append({"model": name, "scope": scope, "n_folds": s["fold"].nunique(),
                         "n_points": len(s), "MAE": mae(s["actual"], s["mean"]),
                         "RMSE": rmse(s["actual"], s["mean"]),
                         "MAPE_nonzero_pct": mape(s["actual"], s["mean"]),
                         "PI95_coverage_pct": float(inside.mean() * 100)})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Forecast COVID-19 cases in Ghana (WHO data).")
    ap.add_argument("--download", action="store_true", help="refresh data/who_ghana_daily.csv from WHO first")
    args = ap.parse_args(argv)
    res_dir, fig_dir = ROOT / "results", ROOT / "figures"
    res_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    if args.download:
        from data.download_who import download
        download()
    daily = load_ghana(DEFAULT_PATH)
    weekly = to_weekly(daily)
    print(f"Daily rows: {len(daily)}; weekly points: {len(weekly)} "
          f"({weekly.index[0].date()} to {weekly.index[-1].date()}); total cases {weekly.sum():,.0f}")
    print(f"Weeks with zero reported cases: {(weekly == 0).mean() * 100:.1f}%")

    stat = stationarity_table(weekly)
    stat.to_csv(res_dir / "stationarity.csv", index=False, float_format="%.4f")
    print(stat.round(4).to_string(index=False))

    stl_res = STL(np.log1p(weekly), period=52, robust=True).fit()
    plots.plot_series_stl(weekly, stl_res, fig_dir / "01_series_stl.png")

    print(f"Rolling-origin CV: initial={INITIAL} weeks, horizon={HORIZON}, expanding window ...")
    cv = run_cv(weekly)
    cv.to_csv(res_dir / "cv_forecasts.csv", index=False, float_format="%.3f")
    metrics = summarise(cv)
    metrics.to_csv(res_dir / "metrics.csv", index=False, float_format="%.3f")
    print(metrics.round(2).to_string(index=False))
    plots.plot_cv_errors(metrics, fig_dir / "03_cv_errors.png")

    allm = metrics[metrics["scope"] == "all"].set_index("model")
    hw_models = [m for m in allm.index if m.startswith("Holt")]
    best_hw = allm.loc[hw_models, "RMSE"].idxmin()
    print(f"Best Holt-Winters variant by CV RMSE: {best_hw}")

    final = {m: MODELS[m](weekly, HORIZON) for m in (best_hw, AR_NAME)}
    pd.concat(final, names=["model", "week_ending"]).round(1).to_csv(res_dir / "final_forecast_28d.csv")
    plots.plot_forecast(weekly, final, cv, [best_hw, AR_NAME], fig_dir / "02_forecast.png")
    for m, f in final.items():
        print(m, "\n", f.round(0).to_string())
    print("Done. See results/ and figures/.")


if __name__ == "__main__":
    main()
