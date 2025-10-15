# Chapter 3 – Methodology

1. Data source and description
- Dataset: WHO COVID-19 daily situation data for Ghana (Date_reported, New_cases, Cumulative_cases, deaths).
- File: data/ghana_data.csv; Frequency: Daily (D).
- Notes: WHO Ghana daily cases; reconstruct New_cases from Cumulative_cases diffs where missing; long low-count tail.

2. Preprocessing
- Parsed dates with format %Y-%m-%d, sorted by date, deduplicated, reindexed to daily frequency.
- Numeric coercion for New_cases, Cumulative_cases, and death fields.
- Reconstructed daily incidences by differencing Cumulative_cases when New_cases was missing; negatives (data revisions) set to missing; final fill with 0 preserves no-change days.
- Non-negativity enforced; optional interpolation smoothed tiny gaps.
- Outliers flagged via robust-MAD on STL residuals (threshold=3.5); winsorized series (upper 99.5th percentile) used for robust modeling.
- Seasonality assumption: weekly (m=7); verified via STL decomposition.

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
- Holdout: last 28 days reserved for evaluation.
- Rolling-origin CV: expanding window, 5 folds, h=7; average CV RMSE reported.

5. Software and reproducibility
- Python 3.11; pandas, numpy, matplotlib, seaborn, scipy, statsmodels, scikit-learn, pmdarima (optional), dataframe-image, openpyxl.
- Full pipeline in code/run_all.py; figures/tables saved under images/.
