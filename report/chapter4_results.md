# Chapter 4 – Results and Discussion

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
- Final 28-day forecasts with 95% intervals: images/final_forecasts.csv and images/10_final_forecasts.png.
- HW intervals via residual-std normal approximation; AR via model confidence intervals.

8. Discussion
- Model choice guided by holdout/CV RMSE and residual whiteness.
- MAPE instability near zeros; emphasize RMSE/MAE/sMAPE.
- Limitations: reporting gaps, revisions, structural breaks, low-count regime; consider SARIMAX with exogenous variables and count models (Poisson/NegBin) in future work.
