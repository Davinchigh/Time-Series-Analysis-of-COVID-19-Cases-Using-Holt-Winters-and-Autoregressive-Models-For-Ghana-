# Forecasting COVID-19 cases in Ghana

Final year project, BSc Statistics with Computer Science, University of Ghana. This repository
is a reproducible pipeline that turns the official WHO daily COVID-19 data for Ghana into weekly
series, tests stationarity, decomposes the series with STL, fits Holt-Winters (exponential
smoothing) and autoregressive (AutoReg) models, and produces 28-day forecasts with 95% prediction
intervals. Models are compared with rolling-origin cross-validation against a naive baseline.

## Key result

Rolling-origin cross-validation, 63 folds, 4-week (28-day) horizon, expanding window starting at
104 weeks. Errors are in cases per week. MAPE uses non-zero actuals only.

| Model | MAE | RMSE | MAPE (non-zero, %) | 95% PI coverage (%) |
|---|---|---|---|---|
| Naive (last week) | 113.4 | 539.9 | 121.2 | 96.8 |
| Holt-Winters (level) | 109.1 | 538.3 | 124.7 | 95.2 |
| Holt-Winters (damped trend) | 636.5 | 5642.8 | 166.8 | 94.0 |
| Holt-Winters (damped trend + annual season) | 119.8 | 662.0 | 133.3 | 92.9 |
| AutoReg (AIC lag) | 256.4 | 1530.4 | 194.5 | 92.9 |

Full table (including wave and post-wave splits): `results/metrics.csv`. Honest reading: the
simple Holt-Winters level model is marginally the best, but only just ahead of the naive baseline;
case counts were dominated by a few large waves in 2020-2022 and are near zero since 2023, so
trend and seasonal terms did not help out of sample. The ADF/KPSS tests on log(1 + cases) are
mixed (ADF p = 0.58, KPSS rejects stationarity); the first difference is stationary on both.

![Forecast](figures/02_forecast.png)

![Series and STL decomposition](figures/01_series_stl.png)

## Method

- Data: WHO daily new cases for Ghana, aggregated to weekly totals (weeks ending Sunday) because
  WHO reports weekly in later periods and leaves other days blank.
- Transform: log(1 + cases) for fitting, back-transformed to counts (forecasts floored at zero).
- Diagnostics: ADF and KPSS tests; STL decomposition (robust, period 52 weeks).
- Models: Holt-Winters variants (level only; damped trend; damped trend with annual seasonality),
  AutoReg with lag order chosen by AIC (1 to 8), and a naive last-week baseline.
- Intervals: simulation (500 paths) for Holt-Winters, model-based intervals for AutoReg.
- Validation: rolling-origin cross-validation, expanding window; MAE, RMSE, MAPE (non-zero actuals).

## How to run

```
python -m venv .venv && .venv\Scripts\activate     # Python 3.11 (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python -m src.run                                  # add --download to refresh the WHO data
```

Run the tests with `python -m pytest`. The full pipeline takes about a minute.

## Project structure

```
src/            data.py (load, weekly aggregation), models.py, cv.py, metrics.py, plots.py, run.py
data/           who_ghana_daily.csv, download_who.py, README.md (source, columns)
results/        metrics.csv, stationarity.csv, cv_forecasts.csv, final_forecast_28d.csv
figures/        01_series_stl.png, 02_forecast.png, 03_cv_errors.png
tests/          pytest tests with a small offline fixture
.github/        CI workflow (installs requirements, runs pytest)
```

## Data source and attribution

Data: WHO COVID-19 Dashboard (https://data.who.int/dashboards/covid19/data), downloaded
2026-12-02. See `data/README.md` for columns and reporting caveats.

## Context

Context: final year project, University of Ghana (BSc Statistics with Computer Science).

Built with help from AI coding assistants for refactoring and tests; methods and analysis by the author.

Licence: see `LICENSE`.
