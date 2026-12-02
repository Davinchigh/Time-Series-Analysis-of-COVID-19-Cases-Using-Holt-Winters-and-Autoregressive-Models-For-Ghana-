"""Figures. Counts are weekly totals of new cases reported to WHO."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SRC = "Data: WHO COVID-19 Dashboard (Ghana), aggregated to weekly totals"
C = {"obs": "#222222", "hw": "#1f6fb2", "ar": "#d1495b", "naive": "#888888"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 100})


def _note(fig):
    fig.text(0.01, 0.005, SRC, fontsize=8, color="#555555", ha="left", va="bottom")


def _finish(fig, out: Path, top: float = 1.0):
    fig.tight_layout(rect=(0, 0.03, 1, top))
    _note(fig)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_series_stl(weekly: pd.Series, stl_res, out: Path):
    fig, ax = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    ax[0].plot(weekly.index, weekly.values, color=C["obs"], lw=1.2)
    ax[0].set_title("Ghana: weekly new COVID-19 cases (top); STL of log(1 + cases), period 52 weeks (below)",
                    loc="left", fontsize=11)
    ax[0].set_ylabel("Cases per week")
    parts = [("Trend", stl_res.trend), ("Seasonal (annual)", stl_res.seasonal), ("Residual", stl_res.resid)]
    for a, (name, v) in zip(ax[1:], parts):
        a.plot(v.index, v.values, color=C["hw"], lw=1.1)
        a.set_ylabel(f"{name}\nlog(1 + cases)")
    ax[-1].set_xlabel("Week ending (Sunday)")
    _finish(fig, out)


def plot_forecast(weekly: pd.Series, final: dict, cv_fc: pd.DataFrame, backtest_models: list, out: Path):
    fig, ax = plt.subplots(2, 1, figsize=(10, 9))
    hist = weekly.iloc[-52:]
    a = ax[0]
    a.plot(hist.index, hist.values, color=C["obs"], lw=1.4, label="Actual (last 52 weeks)")
    for name, f in final.items():
        col = C["hw"] if name.startswith("Holt") else C["ar"]
        a.plot(f.index, f["mean"], color=col, lw=2, marker="o", ms=4, label=f"{name}: forecast")
        a.fill_between(f.index, f["lo"], f["hi"], color=col, alpha=0.18, label=f"{name}: 95% PI")
    a.set_title("28-day (4-week) forecast with 95% prediction intervals", loc="left", fontsize=11)
    a.set_ylabel("Cases per week")
    a.set_xlabel("Week ending (Sunday)")
    a.legend(fontsize=8, ncol=2)

    b = ax[1]
    first = cv_fc[cv_fc["model"] == backtest_models[0]]
    b.plot(first["week_ending"], first["actual"], color=C["obs"], lw=1.4, label="Actual")
    for m in backtest_models:
        d = cv_fc[cv_fc["model"] == m]
        col = C["hw"] if m.startswith("Holt") else C["ar"]
        b.plot(d["week_ending"], d["mean"], color=col, lw=1, label=f"{m}: 4-week-ahead forecast")
        b.fill_between(d["week_ending"], d["lo"], d["hi"], color=col, alpha=0.15)
    b.set_yscale("symlog", linthresh=10)
    b.set_ylim(bottom=0)
    b.set_title("Rolling-origin backtest: each 4-week window forecast from data available at its origin",
                loc="left", fontsize=11)
    b.set_ylabel("Cases per week (symlog scale)")
    b.set_xlabel("Week ending (Sunday)")
    b.legend(fontsize=8)
    _finish(fig, out)


def plot_cv_errors(metrics: pd.DataFrame, out: Path):
    d = metrics[metrics["scope"] == "all"].set_index("model")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for a, col in zip(ax, ["MAE", "RMSE"]):
        s = d[col].sort_values(ascending=False)
        s.plot.barh(ax=a, color=C["hw"])
        a.set_xlabel(f"{col} (cases per week)")
        a.set_ylabel("")
        a.set_title(f"Rolling-origin CV {col}", loc="left", fontsize=11)
        a.grid(axis="y", alpha=0)
        for i, v in enumerate(s):
            a.text(v, i, f" {v:,.0f}", va="center", fontsize=8)
    fig.suptitle("Cross-validation error by model (4-week horizon, all folds; lower is better)",
                 x=0.01, ha="left", fontsize=11)
    _finish(fig, out, top=0.95)
