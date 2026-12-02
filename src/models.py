"""Forecasting models. All fit on log1p(weekly cases) and return back-transformed forecasts.

Each forecaster takes (train: pd.Series with a weekly DatetimeIndex, horizon: int) and
returns a DataFrame with columns mean, lo, hi (95% prediction interval) in case counts.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg, ar_select_order
from statsmodels.tsa.holtwinters import ExponentialSmoothing

MAX_LAG = 8
N_SIM = 500


def _future_index(train: pd.Series, horizon: int) -> pd.DatetimeIndex:
    return pd.date_range(train.index[-1] + pd.Timedelta(weeks=1), periods=horizon, freq="W-SUN")


def _back(mean, lo, hi, idx) -> pd.DataFrame:
    out = pd.DataFrame({"mean": mean, "lo": lo, "hi": hi}, index=idx)
    return np.expm1(out).clip(lower=0.0)


def forecast_naive(train: pd.Series, horizon: int) -> pd.DataFrame:
    """Baseline: repeat the last observed week; interval from the in-sample one-step errors."""
    z = np.log1p(train.to_numpy())
    sd = float(np.std(np.diff(z), ddof=1))
    h = np.arange(1, horizon + 1)
    mean = np.full(horizon, z[-1])
    w = 1.96 * sd * np.sqrt(h)
    return _back(mean, mean - w, mean + w, _future_index(train, horizon))


def _hw(train: pd.Series, horizon: int, trend, damped, seasonal=None, seasonal_periods=None):
    z = pd.Series(np.log1p(train.to_numpy()), index=train.index)
    z.index.freq = "W-SUN"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            z, trend=trend, damped_trend=damped, seasonal=seasonal,
            seasonal_periods=seasonal_periods, initialization_method="estimated",
        )
        res = model.fit()
        sims = res.simulate(horizon, repetitions=N_SIM, error="add", random_state=0)
    sims = np.asarray(sims)
    mean = np.asarray(res.forecast(horizon))
    lo, hi = np.percentile(sims, [2.5, 97.5], axis=1)
    return _back(mean, np.minimum(lo, mean), np.maximum(hi, mean), _future_index(train, horizon))


def forecast_hw_level(train, horizon):
    """Holt-Winters family: simple exponential smoothing (level only)."""
    return _hw(train, horizon, trend=None, damped=False)


def forecast_hw_damped(train, horizon):
    """Holt-Winters family: additive damped trend, no seasonality."""
    return _hw(train, horizon, trend="add", damped=True)


def forecast_hw_seasonal(train, horizon):
    """Holt-Winters with additive damped trend and an annual (52-week) additive seasonal."""
    return _hw(train, horizon, trend="add", damped=True, seasonal="add", seasonal_periods=52)


def forecast_autoreg(train: pd.Series, horizon: int) -> pd.DataFrame:
    """AutoReg(p) with p chosen by AIC (1..MAX_LAG) on the training window."""
    z = pd.Series(np.log1p(train.to_numpy()), index=train.index)
    z.index.freq = "W-SUN"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = ar_select_order(z, maxlag=MAX_LAG, ic="aic", trend="c")
        lags = sel.ar_lags if sel.ar_lags else [1]
        res = AutoReg(z, lags=lags, trend="c").fit()
        pred = res.get_prediction(start=len(z), end=len(z) + horizon - 1)
        ci = pred.conf_int(alpha=0.05)
    mean = np.asarray(pred.predicted_mean)
    return _back(mean, ci.iloc[:, 0].to_numpy(), ci.iloc[:, 1].to_numpy(), _future_index(train, horizon))


MODELS = {
    "Naive (last week)": forecast_naive,
    "Holt-Winters (level)": forecast_hw_level,
    "Holt-Winters (damped trend)": forecast_hw_damped,
    "Holt-Winters (damped trend + annual season)": forecast_hw_seasonal,
    "AutoReg (AIC lag)": forecast_autoreg,
}
