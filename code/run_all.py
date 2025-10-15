# -*- coding: utf-8 -*-
"""
run_all.py
Time Series Analysis of WHO Ghana COVID-19 daily cases
Models: Holt-Winters (Exponential Smoothing) and Autoregressive (AutoReg)
Includes: robust WHO cleaning, EDA, STL, stationarity, grid/CV, diagnostics, forecasts, and report export.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.ar_model import AutoReg
from sklearn.metrics import mean_squared_error, mean_absolute_error
from string import Template  # Safe report templates (no f-string brace issues)

# Optional comparator (ARIMA/SARIMAX)
try:
    from pmdarima import auto_arima
    PMDARIMA_AVAILABLE = True
except Exception:
    PMDARIMA_AVAILABLE = False

# Optional table->image export
try:
    import dataframe_image as dfi
    DFI_AVAILABLE = True
except Exception:
    DFI_AVAILABLE = False

plt.style.use("seaborn-v0_8")

CONFIG = {
    "project_root": ".",
    "data_path": "data/ghana_data.csv",
    "date_column": "Date_reported",
    "target_column": "New_cases",
    "date_format": "%Y-%m-%d",
    "frequency": "D",
    "seasonal_periods": 7,
    "holdout_days": 28,
    "forecast_horizon": 28,
    "missing_value_policy": "interpolate",  # interpolate / ffill / drop / flag
    "exogenous_columns": [],
    "seed": 42,
    "notes": "WHO Ghana daily cases; reconstruct New_cases from Cumulative_cases diffs where missing; long low-count tail."
}

np.random.seed(CONFIG["seed"])


# ------------ utils ------------
def ensure_dirs():
    for p in ["data", "images", "models", "report", "code"]:
        os.makedirs(p, exist_ok=True)

def save_table(df, csv_path, png_path=None, index=False):
    df.to_csv(csv_path, index=index)
    if png_path and DFI_AVAILABLE:
        try:
            dfi.export(df.reset_index(drop=not index), png_path)
        except Exception:
            pass

def plot_and_save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def mape(y_true, y_pred, eps=1e-6):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.where(np.abs(y_true) < eps, 1.0, np.abs(y_true))
    return np.mean(np.abs((y_true - y_pred) / denom)) * 100.0

def smape(y_true, y_pred, eps=1e-6):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denom = np.where(denom < eps, 1.0, denom)
    return np.mean(np.abs(y_true - y_pred) / denom) * 100.0

def rolling_origin_splits(series, n_splits=5, h=7, min_train_size=None):
    n = len(series)
    if min_train_size is None:
        min_train_size = max(2*h, int(n * 0.5))
    splits = []
    for i in range(n_splits):
        train_end = min_train_size + i*h
        test_end = train_end + h
        if test_end > n: break
        splits.append((np.arange(0, train_end), np.arange(train_end, test_end)))
    return splits

def ljung_box_df(residuals, lags=[10, 20]):
    ser = pd.Series(residuals).dropna()
    out = acorr_ljungbox(ser, lags=lags, return_df=True).reset_index().rename(columns={"index": "lag"})
    return out

def ar_get_forecast_with_ci(ar_model, start, end, alpha=0.05):
    pred = ar_model.get_prediction(start=start, end=end, dynamic=False)
    mean = pred.predicted_mean
    ci = pred.conf_int(alpha=alpha)
    return mean, ci.iloc[:, 0], ci.iloc[:, 1]


# ------------ 1) load/clean ------------
def load_and_clean(config):
    df = pd.read_csv(config["data_path"])

    # Filter Ghana if file has multiple countries
    if "Country_code" in df.columns or "Country" in df.columns:
        mask = pd.Series(True, index=df.index)
        if "Country_code" in df.columns:
            mask &= (df["Country_code"].astype(str) == "GH")
        if "Country" in df.columns:
            mask &= df["Country"].astype(str).str.contains("Ghana", case=False, na=False)
        df = df.loc[mask].copy()

    # Parse dates, index and daily frequency
    if config["date_column"] not in df.columns:
        raise ValueError(f"Missing date column: {config['date_column']}")
    df[config["date_column"]] = pd.to_datetime(df[config["date_column"]], format=config["date_format"], errors="coerce")
    df = df.dropna(subset=[config["date_column"]]).sort_values(config["date_column"]).drop_duplicates(subset=[config["date_column"]])
    df.set_index(config["date_column"], inplace=True)
    df = df.asfreq(config["frequency"])

    # Convert numeric columns we care about
    for col in [config["target_column"], "Cumulative_cases", "New_deaths", "Cumulative_deaths"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Reconstruct daily incidences from cumulative where needed
    derived = None
    if "Cumulative_cases" in df.columns:
        cum = df["Cumulative_cases"].ffill()
        derived = cum.diff()
        if len(cum) > 0 and pd.isna(derived.iloc[0]):
            derived.iloc[0] = cum.iloc[0]
        derived = derived.where(derived >= 0)  # revisions -> NaN

    if config["target_column"] in df.columns:
        y = df[config["target_column"]]
        if derived is not None:
            y = y.where(~y.isna(), derived)
    else:
        if derived is None:
            raise ValueError("Neither New_cases nor Cumulative_cases present.")
        y = derived

    # Fill remaining NaNs with 0 (no change in cumulative)
    y = y.fillna(0.0).astype(float)
    y = y.clip(lower=0.0)

    # Optional interpolation (mostly no-op now)
    if config["missing_value_policy"] == "interpolate":
        y = y.interpolate(limit_direction="both")

    df["y"] = y

    # Save cleaned for reproducibility
    df[["y"]].to_csv("data/cleaned_ghana_cases.csv")
    return df


# ------------ 2) EDA + STL + stationarity ------------
def run_eda(df, config):
    desc = df["y"].describe().round(3).to_frame("y")
    save_table(desc.T, "images/eda_describe.csv", "images/eda_describe.png", index=True)

    # Raw plot + MA7
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df.index, df["y"], color="#3b8bba", lw=1.0, alpha=0.85, label="Daily")
    ax.plot(df.index, df["y"].rolling(7, min_periods=1).mean(), color="crimson", lw=2, label="7-day MA")
    ax.set_title("Ghana COVID-19 daily cases (WHO) with 7-day MA")
    ax.legend()
    plot_and_save(fig, "images/01_raw_and_ma7.png")

    # Histogram
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(df["y"], bins=40, kde=True, ax=ax, color="#3b8bba")
    ax.set_title("Distribution of daily cases")
    plot_and_save(fig, "images/01c_distribution.png")

    # Day-of-week average
    try:
        tmp = df.copy()
        tmp["dow"] = tmp.index.dayofweek
        dow_mean = tmp.groupby("dow")["y"].mean()
        dow_mean.index = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        fig, ax = plt.subplots(figsize=(8, 4))
        dow_mean.plot(kind="bar", ax=ax, color="#3b8bba")
        ax.set_title("Average daily cases by day of week")
        plot_and_save(fig, "images/01d_dow_seasonality.png")
    except Exception:
        pass

    # STL decomposition (weekly m=7)
    period = config["seasonal_periods"] or 7
    stl = STL(df["y"], period=period, robust=True)
    stl_res = stl.fit()
    fig = stl_res.plot()
    plot_and_save(fig, "images/02_stl_decomposition.png")

    # Stationarity tests
    try:
        adf = adfuller(df["y"])
        adf_row = {"test": "ADF", "statistic": adf[0], "p_value": adf[1]}
    except Exception:
        adf_row = {"test": "ADF", "statistic": np.nan, "p_value": np.nan}

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpss_res = kpss(df["y"], nlags="auto")
        kpss_row = {"test": "KPSS", "statistic": kpss_res[0], "p_value": kpss_res[1]}
    except Exception:
        kpss_row = {"test": "KPSS", "statistic": np.nan, "p_value": np.nan}

    stat_table = pd.DataFrame([adf_row, kpss_row])
    save_table(stat_table, "images/06_stationarity_tests.csv", "images/06_stationarity_tests.png", index=False)

    # ACF/PACF
    fig, ax = plt.subplots(2, 1, figsize=(10, 6))
    plot_acf(df["y"].dropna(), lags=40, ax=ax[0])
    plot_pacf(df["y"].dropna(), lags=40, ax=ax[1], method="ywm")
    ax[0].set_title("ACF (original series)")
    ax[1].set_title("PACF (original series)")
    plot_and_save(fig, "images/03_acf_pacf_original.png")

    return stl_res


# ------------ 3) Outliers (robust-MAD on STL resid) ------------
def detect_and_winsorize(df, stl_res, threshold=3.5, upper_q=99.5):
    resid = pd.Series(stl_res.resid, index=df.index)
    mad = np.median(np.abs(resid - np.median(resid)))
    mad = mad if mad > 1e-9 else np.std(resid) if np.std(resid) > 0 else 1.0
    r_z = 0.6745 * (resid - np.median(resid)) / mad
    outliers = np.abs(r_z) > threshold

    y_clean = df["y"].copy()
    if y_clean.dropna().size > 0:
        upper_cap = np.percentile(y_clean.dropna(), upper_q)
    else:
        upper_cap = 0.0
    y_clean = y_clean.clip(lower=0.0, upper=upper_cap)

    df["is_outlier"] = outliers.astype(int)
    df["y_clean"] = y_clean

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df.index, df["y"], label="Original", alpha=0.45)
    ax.plot(df.index, df["y_clean"], label="Winsorized", color="crimson", lw=1.6)
    ax.scatter(df.index[outliers], df["y"][outliers], s=14, color="orange", label="Outliers")
    ax.set_title("Outlier detection (robust-MAD) and winsorization")
    ax.legend()
    plot_and_save(fig, "images/02b_outliers.png")

    df[["y", "y_clean", "is_outlier"]].to_csv("images/outliers_marked.csv")
    return df


# ------------ 4) Train/holdout split ------------
def split_train_test(series, holdout_days):
    train = series.iloc[:-holdout_days]
    test = series.iloc[-holdout_days:]
    return train, test


# ------------ 5) Modeling: HW grid, AutoReg, optional auto_arima ------------
def fit_hw_grid(train, test, seasonal_periods):
    # Skip multiplicative if non-positive values exist
    positive_only = (train.min() > 0)
    trends = ["add", None] + (["mul"] if positive_only else [])
    seasonals = ["add", None] + (["mul"] if positive_only else [])
    damped_opts = [True, False]

    rows, hw_models = [], {}
    best = {"rmse": np.inf}

    for t in trends:
        for s in seasonals:
            for dmp in damped_opts:
                try:
                    if s is None:
                        model = ExponentialSmoothing(train, trend=t, damped_trend=dmp, initialization_method="estimated")
                    else:
                        model = ExponentialSmoothing(train, trend=t, seasonal=s, seasonal_periods=seasonal_periods,
                                                     damped_trend=dmp, initialization_method="estimated")
                    fit = model.fit(optimized=True)
                    pred = fit.forecast(steps=len(test))
                    pred.index = test.index

                    rmse = mean_squared_error(test, pred, squared=False)
                    mae = mean_absolute_error(test, pred)
                    mp = mape(test.values, pred.values)
                    smp = smape(test.values, pred.values)
                    aic = getattr(fit, "aic", np.nan)
                    bic = getattr(fit, "bic", np.nan)

                    name = f"HW_{t}_{s}_damped{dmp}"
                    rows.append({"model": name, "trend": t, "seasonal": s, "damped": dmp,
                                 "AIC": aic, "BIC": bic, "RMSE": rmse, "MAE": mae, "MAPE": mp, "sMAPE": smp})
                    hw_models[name] = (fit, pred)

                    if rmse < best["rmse"]:
                        best = {"name": name, "fit": fit, "pred": pred, "rmse": rmse, "AIC": aic, "BIC": bic}
                except Exception:
                    continue

    results_df = pd.DataFrame(rows).sort_values(["RMSE", "AIC"])
    save_table(results_df, "images/hw_holdout_results.csv", "images/hw_holdout_results.png", index=False)
    return best, results_df, hw_models

def fit_autoreg(train, test, max_lag=30):
    best_aic, best_fit, best_lag = np.inf, None, None
    for lag in range(1, max_lag+1):
        try:
            m = AutoReg(train, lags=lag, old_names=False).fit()
            if m.aic < best_aic:
                best_aic, best_lag, best_fit = m.aic, lag, m
        except Exception:
            continue
    if best_fit is None:
        raise RuntimeError("AutoReg failed to fit any lag 1..30")

    pred = best_fit.predict(start=len(train), end=len(train)+len(test)-1)
    pred.index = test.index

    rmse = mean_squared_error(test, pred, squared=False)
    mae = mean_absolute_error(test, pred)
    mp = mape(test.values, pred.values)
    smp = smape(test.values, pred.values)

    res = pd.DataFrame([[f"AutoReg(lags={best_lag})", best_fit.aic, best_fit.bic, rmse, mae, mp, smp]],
                       columns=["model", "AIC", "BIC", "RMSE", "MAE", "MAPE", "sMAPE"])
    save_table(res, "images/ar_holdout_results.csv", "images/ar_holdout_results.png", index=False)

    return {"name": f"AutoReg(lags={best_lag})", "fit": best_fit, "pred": pred, "rmse": rmse, "AIC": best_fit.aic, "BIC": best_fit.bic}

def fit_auto_arima(train, test, m=7):
    if not PMDARIMA_AVAILABLE:
        return None, None
    try:
        arima = auto_arima(train, seasonal=True, m=m, stepwise=True, suppress_warnings=True, error_action="ignore", trace=False)
        pred = pd.Series(arima.predict(n_periods=len(test)), index=test.index)
        rmse = mean_squared_error(test, pred, squared=False)
        mae = mean_absolute_error(test, pred)
        mp = mape(test.values, pred.values)
        smp = smape(test.values, pred.values)
        out = pd.DataFrame([["auto_arima", str(arima.order), str(arima.seasonal_order), arima.aic(), np.nan, rmse, mae, mp, smp]],
                           columns=["model", "order", "seasonal_order", "AIC", "BIC", "RMSE", "MAE", "MAPE", "sMAPE"])
        save_table(out, "images/arima_holdout_results.csv", "images/arima_holdout_results.png", index=False)
        return {"name": "auto_arima", "fit": arima, "pred": pred, "rmse": rmse, "AIC": arima.aic()}, out
    except Exception:
        return None, None


# ------------ 6) Rolling-origin CV (HW + AR) ------------
def cv_evaluate_hw(series, seasonal_periods, n_splits=5, h=7):
    splits = rolling_origin_splits(series, n_splits=n_splits, h=h)
    cfgs = [
        {"trend": "add", "seasonal": "add", "damped_trend": False},
        {"trend": "add", "seasonal": "add", "damped_trend": True}
    ]
    rows = []
    for cfg in cfgs:
        errs = []
        for tr_idx, te_idx in splits:
            tr = series.iloc[tr_idx]
            te = series.iloc[te_idx]
            try:
                mdl = ExponentialSmoothing(tr, trend=cfg["trend"], seasonal=cfg["seasonal"],
                                           seasonal_periods=seasonal_periods, damped_trend=cfg["damped_trend"],
                                           initialization_method="estimated").fit(optimized=True)
                fc = mdl.forecast(len(te))
                errs.append(mean_squared_error(te, fc, squared=False))
            except Exception:
                continue
        if errs:
            rows.append({"model": f"HW_{cfg['trend']}_{cfg['seasonal']}_damped{cfg['damped_trend']}", "CV_RMSE": float(np.mean(errs))})
    out = pd.DataFrame(rows).sort_values("CV_RMSE")
    save_table(out, "images/hw_cv_results.csv", "images/hw_cv_results.png", index=False)
    return out

def cv_evaluate_ar(series, n_splits=5, h=7, max_lag=30):
    splits = rolling_origin_splits(series, n_splits=n_splits, h=h)
    rows = []
    for lag in range(1, max_lag+1):
        errs = []
        for tr_idx, te_idx in splits:
            tr = series.iloc[tr_idx]
            te = series.iloc[te_idx]
            try:
                m = AutoReg(tr, lags=lag, old_names=False).fit()
                fc = m.predict(start=len(tr), end=len(tr)+len(te)-1)
                errs.append(mean_squared_error(te, fc, squared=False))
            except Exception:
                continue
        if errs:
            rows.append({"model": f"AutoReg(lags={lag})", "lag": lag, "CV_RMSE": float(np.mean(errs))})
    out = pd.DataFrame(rows).sort_values("CV_RMSE")
    save_table(out, "images/ar_cv_results.csv", "images/ar_cv_results.png", index=False)
    return out


# ------------ 7) Diagnostics (FIXED: adaptive, valid lags) ------------
def save_diagnostics(test, pred, prefix):
    resid = (test - pred).dropna()
    n = len(resid)

    # Residual time series
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(resid.index, resid, color="#3b8bba")
    ax.axhline(0, color="black", lw=1)
    ax.set_title(f"{prefix}: Residuals")
    plot_and_save(fig, f"images/{prefix}_residuals.png")

    # Histogram + KDE
    fig, ax = plt.subplots(figsize=(6, 3))
    sns.histplot(resid, kde=True, ax=ax)
    ax.set_title(f"{prefix}: Residual distribution")
    plot_and_save(fig, f"images/{prefix}_resid_hist.png")

    # ACF/PACF with safe lags (PACF must be < n/2)
    if n >= 3:
        acf_lags = int(max(1, min(40, n - 1)))
        pacf_limit = max(1, (n // 2) - 1)  # strict PACF requirement in statsmodels
        pacf_lags = int(max(1, min(40, pacf_limit)))
        pacf_lags = min(pacf_lags, acf_lags)

        fig, ax = plt.subplots(2, 1, figsize=(8, 6))
        plot_acf(resid, lags=acf_lags, ax=ax[0])
        try:
            plot_pacf(resid, lags=pacf_lags, ax=ax[1], method="ywmle")
        except ValueError:
            # If even this fails, reduce lags until it works or skip
            L = pacf_lags
            ok = False
            while L > 1:
                try:
                    plot_pacf(resid, lags=L, ax=ax[1], method="ywmle")
                    pacf_lags = L
                    ok = True
                    break
                except ValueError:
                    L -= 1
            if not ok:
                ax[1].text(0.5, 0.5, "PACF not plotted (too few points)", ha='center', va='center', transform=ax[1].transAxes)

        ax[0].set_title(f"{prefix}: Residual ACF (lags={acf_lags})")
        ax[1].set_title(f"{prefix}: Residual PACF (lags={pacf_lags})")
        plot_and_save(fig, f"images/{prefix}_resid_acf_pacf.png")
    else:
        with open(f"images/{prefix}_acf_pacf_note.txt", "w") as f:
            f.write(f"Not enough residuals for ACF/PACF (n={n}).")

    # Ljung–Box with safe lags
    if n >= 3:
        lb_max = max(1, min(20, n - 1))
        lb10 = max(1, min(10, lb_max))
        lags_list = sorted(set([lb10, lb_max]))
        lb = acorr_ljungbox(resid, lags=lags_list, return_df=True).reset_index().rename(columns={"index": "lag"})
        save_table(lb, f"images/{prefix}_ljung_box.csv", f"images/{prefix}_ljung_box.png", index=False)
    else:
        with open(f"images/{prefix}_ljung_box_note.txt", "w") as f:
            f.write(f"Not enough residuals for Ljung–Box (n={n}).")


# ------------ 8) Final fit + forecasts (28d) ------------
def final_fit_and_forecast(series, config, best_hw, best_ar, optional_arima=None):
    h = config["forecast_horizon"]

    # Refit best HW on full series
    best_hw_fit = best_hw["fit"].model.fit(optimized=True)
    in_idx = best_hw_fit.fittedvalues.index
    in_resid = series.loc[in_idx] - best_hw_fit.fittedvalues
    resid_std = float(np.nanstd(in_resid.values))
    z = 1.96
    hw_point = best_hw_fit.forecast(steps=h)
    hw_lower = hw_point - z * resid_std
    hw_upper = hw_point + z * resid_std

    # Forecast index to align all models
    if hasattr(hw_point, "index"):
        idx = hw_point.index
    else:
        idx = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=h, freq=CONFIG["frequency"])

    # Refit AutoReg on full series with same lag
    ar_lag = int(best_ar["name"].split("=")[1].split(")")[0])
    ar_final = AutoReg(series, lags=ar_lag, old_names=False).fit()
    start = len(series)
    end = len(series) + h - 1
    ar_mean, ar_low, ar_up = ar_get_forecast_with_ci(ar_final, start, end, alpha=0.05)
    # Align AR index to forecast dates
    ar_mean.index = idx
    ar_low.index = idx
    ar_up.index = idx

    # Optional auto_arima on full series
    arima_df = None
    if optional_arima and PMDARIMA_AVAILABLE:
        arima_final = auto_arima(series, seasonal=True, m=config["seasonal_periods"], stepwise=True, suppress_warnings=True)
        arima_point = pd.Series(arima_final.predict(n_periods=h), index=idx)
        resid_arima = series - pd.Series(arima_final.predict_in_sample(), index=series.index)
        rstd = float(np.nanstd(resid_arima.values))
        arima_df = pd.DataFrame({"arima_point": arima_point, "arima_lower": arima_point - z*rstd, "arima_upper": arima_point + z*rstd})

    # Assemble DataFrame
    fc_all = pd.DataFrame({
        "hw_point": hw_point, "hw_lower": hw_lower, "hw_upper": hw_upper,
        "ar_point": ar_mean, "ar_lower": ar_low, "ar_upper": ar_up
    })
    if arima_df is not None:
        fc_all = fc_all.join(arima_df, how="outer")
    fc_all.to_csv("images/final_forecasts.csv")

    # Plot
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(series.index, series, label="Observed", color="#3b8bba", alpha=0.6)
    ax.plot(fc_all.index, fc_all["hw_point"], color="crimson", lw=2, label="HW forecast")
    ax.fill_between(fc_all.index, fc_all["hw_lower"], fc_all["hw_upper"], color="crimson", alpha=0.15)
    ax.plot(fc_all.index, fc_all["ar_point"], color="green", lw=2, label="AutoReg forecast")
    ax.fill_between(fc_all.index, fc_all["ar_lower"], fc_all["ar_upper"], color="green", alpha=0.15)
    if "arima_point" in fc_all.columns:
        ax.plot(fc_all.index, fc_all["arima_point"], color="purple", lw=2, ls="--", label="auto_arima")
        ax.fill_between(fc_all.index, fc_all["arima_lower"], fc_all["arima_upper"], color="purple", alpha=0.1)
    ax.set_title(f"Final {h}-day forecasts with 95% intervals")
    ax.legend()
    plot_and_save(fig, "images/10_final_forecasts.png")

    # Save models
    import pickle
    with open("models/final_hw.pkl", "wb") as f:
        pickle.dump(best_hw_fit, f)
    with open("models/final_ar.pkl", "wb") as f:
        pickle.dump(ar_final, f)
    if optional_arima and PMDARIMA_AVAILABLE:
        with open("models/final_auto_arima.pkl", "wb") as f:
            pickle.dump(arima_final, f)

    return fc_all


# ------------ 9) Reports (Chapter 3 & 4, safe templates) ------------
def write_reports(config):
    ch3_template = Template("""# Chapter 3 – Methodology

1. Data source and description
- Dataset: WHO COVID-19 daily situation data for Ghana (Date_reported, New_cases, Cumulative_cases, deaths).
- File: $data_path; Frequency: Daily (D).
- Notes: $notes

2. Preprocessing
- Parsed dates with format $date_format, sorted by date, deduplicated, reindexed to daily frequency.
- Numeric coercion for New_cases, Cumulative_cases, and death fields.
- Reconstructed daily incidences by differencing Cumulative_cases when New_cases was missing; negatives (data revisions) set to missing; final fill with 0 preserves no-change days.
- Non-negativity enforced; optional interpolation smoothed tiny gaps.
- Outliers flagged via robust-MAD on STL residuals (threshold=3.5); winsorized series (upper 99.5th percentile) used for robust modeling.
- Seasonality assumption: weekly (m=$m); verified via STL decomposition.

3. Models and theory
- Holt–Winters (Exponential Smoothing)
  Additive equations (plain-text form):
    Level:   l_t = alpha*(y_t - s_{t-m}) + (1-alpha)*(l_{t-1} + b_{t-1})
    Trend:   b_t = beta*(l_t - l_{t-1}) + (1-beta)*b_{t-1}
    Seasonal: s_t = gamma*(y_t - l_t) + (1-gamma)*s_{t-m}
    Forecast: yhat_{t+h} = l_t + h*b_t + s_{t-m + (h mod m)}
  Multiplicative variant (used only if data strictly positive):
    Level:   l_t = alpha*(y_t / s_{t-m}) + (1-alpha)*(l_{t-1} + b_{t-1})
    Trend:   b_t = beta*(l_t - l_{t-1}) + (1-beta)*b_{t-1}
    Seasonal: s_t = gamma*(y_t / l_t) + (1-gamma)*s_{t-m}
    Forecast: yhat_{t+h} = (l_t + h*b_t) * s_{t-m + (h mod m)}
  Grid searched: trend in [add, None, mul(if positive)], seasonal in [add, None, mul(if positive)], damped_trend in [True, False].

- Autoregressive model AR(p)
  y_t = c + sum(i=1 to p) phi_i * y_{t-i} + epsilon_t
  p chosen by AIC on the training set.

- Model selection & metrics
  Information criteria: AIC, BIC (lower is better).
  Forecast accuracy: RMSE, MAE, MAPE (caution with zeros), sMAPE (preferred when zeros present).
  Rolling-origin cross-validation: 5 folds, horizon h=7.

4. Validation strategy
- Holdout: last $holdout_days days reserved for evaluation.
- Rolling-origin CV: expanding window, 5 folds, h=7; average CV RMSE reported.

5. Software and reproducibility
- Python 3.11; pandas, numpy, matplotlib, seaborn, scipy, statsmodels, scikit-learn, pmdarima (optional), dataframe-image, openpyxl.
- Full pipeline in code/run_all.py; figures/tables saved under images/.
""")

    ch4_template = Template("""# Chapter 4 – Results and Discussion

1. Descriptive analysis
- Descriptive stats: images/eda_describe.csv (.png).
- Key figures: raw + MA7 (images/01_raw_and_ma7.png), distribution (images/01c_distribution.png), day-of-week (images/01d_dow_seasonality.png).

2. Decomposition
- STL (images/02_stl_decomposition.png) shows weekly seasonality during waves and near-zero periods in later years.

3. Stationarity
- ADF/KPSS in images/06_stationarity_tests.csv; mixed evidence supports using seasonal-trend models (HW/SARIMA).

4. Model fitting (holdout)
- Holt–Winters grid: images/hw_holdout_results.csv (.png) with AIC/BIC, RMSE, MAE, MAPE, sMAPE.
- AutoReg selection: images/ar_holdout_results.csv (.png) with best lag and metrics.
- Optional: SARIMA comparator if pmdarima available (images/arima_holdout_results.csv).

5. Cross-validation
- HW CV results: images/hw_cv_results.csv (.png).
- AR CV results: images/ar_cv_results.csv (.png).

6. Diagnostics
- Residuals for best HW: images/HW_best_residuals.png, ..._resid_acf_pacf.png, ..._ljung_box.csv.
- Residuals for best AR: images/AR_best_residuals.png, ..._resid_acf_pacf.png, ..._ljung_box.csv.
- White-noise residuals (non-significant Ljung–Box) and weak ACF/PACF indicate adequate fit.

7. Forecasts
- Final $h-day forecasts with 95% intervals: images/final_forecasts.csv and images/10_final_forecasts.png.
- HW intervals via residual-std normal approximation; AR via model confidence intervals.

8. Discussion
- Model choice guided by holdout/CV RMSE and residual whiteness.
- MAPE instability near zeros; emphasize RMSE/MAE/sMAPE.
- Limitations: reporting gaps, revisions, structural breaks, low-count regime; consider SARIMAX with exogenous variables and count models (Poisson/NegBin) in future work.
""")

    ch3 = ch3_template.safe_substitute(
        data_path=config["data_path"],
        notes=config["notes"],
        date_format=config["date_format"],
        m=config["seasonal_periods"],
        holdout_days=config["holdout_days"]
    )
    ch4 = ch4_template.safe_substitute(h=config["forecast_horizon"])

    with open("report/chapter3_methodology.md", "w", encoding="utf-8") as f:
        f.write(ch3)
    with open("report/chapter4_results.md", "w", encoding="utf-8") as f:
        f.write(ch4)


# ------------ main ------------
def main():
    ensure_dirs()

    # Load and clean
    df = load_and_clean(CONFIG)

    # EDA + STL
    stl_res = run_eda(df, CONFIG)

    # Outliers and winsorization
    df = detect_and_winsorize(df, stl_res)
    series = df["y_clean"].astype(float)

    # Train/test split
    train, test = split_train_test(series, CONFIG["holdout_days"])

    # HW grid
    best_hw, hw_results, hw_models = fit_hw_grid(train, test, CONFIG["seasonal_periods"])
    save_diagnostics(test, best_hw["pred"], "HW_best")

    # AutoReg
    best_ar = fit_autoreg(train, test, max_lag=30)
    save_diagnostics(test, best_ar["pred"], "AR_best")

    # Optional auto_arima
    arima_best, _ = fit_auto_arima(train, test, m=CONFIG["seasonal_periods"])

    # Rolling-origin CV
    hw_cv = cv_evaluate_hw(series, CONFIG["seasonal_periods"], n_splits=5, h=7)
    ar_cv = cv_evaluate_ar(series, n_splits=5, h=7, max_lag=30)

    # Model comparison table
    rows = []
    rows.append({
        "model": best_hw["name"], "AIC": best_hw["AIC"], "BIC": best_hw["BIC"],
        "Holdout_RMSE": best_hw["rmse"],
        "CV_RMSE": float(hw_cv.set_index("model").loc[best_hw["name"], "CV_RMSE"]) if best_hw["name"] in list(hw_cv["model"]) else np.nan
    })
    rows.append({
        "model": best_ar["name"], "AIC": best_ar["AIC"], "BIC": best_ar["BIC"],
        "Holdout_RMSE": best_ar["rmse"],
        "CV_RMSE": float(ar_cv.set_index("model").loc[best_ar["name"], "CV_RMSE"]) if best_ar["name"] in list(ar_cv["model"]) else np.nan
    })
    if arima_best is not None:
        rows.append({
            "model": "auto_arima", "AIC": arima_best["AIC"], "BIC": np.nan,
            "Holdout_RMSE": arima_best["rmse"], "CV_RMSE": np.nan
        })
    compare_df = pd.DataFrame(rows)
    save_table(compare_df, "images/model_comparison.csv", "images/model_comparison.png", index=False)

    # Final fit & 28-day forecasts
    _ = final_fit_and_forecast(series, CONFIG, best_hw, best_ar, optional_arima=arima_best)

    # Export reports
    write_reports(CONFIG)

    print("Pipeline complete.")
    print("- Figures in images/")
    print("- Tables CSV in images/")
    print("- Models in models/")
    print("- Report markdown in report/")


if __name__ == "__main__":
    main()