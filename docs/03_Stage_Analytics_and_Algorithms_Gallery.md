# 4b. Analytics & Machine Learning Algorithms Gallery

This gallery presents visual snapshots of **every analytical stage** executed on the 13.8-year Jharkhand dataset alongside **all machine learning and baseline algorithms evaluated**.

---

## Stage 1 — 13.8-Year Demand Trajectory & Structural Break Audit
![Historical Demand Trajectory and March 2024 Break](../images/analytics/01_historical_demand_and_break.png)
* **Insight:** Captures `5,061` consecutive days (`2013-01-01` to `2026-11-09`) and pinpoints the `+15.0%` overnight step on **March 1, 2024** verified via CEA balances (`88.3% → 99.1%` coverage).

---

## Stage 2 — Weather Non-Linearity & Empirical Seasonality
![Weather Thermal Curve and Seasonality](../images/analytics/02_weather_thermal_curve_and_seasonality.png)
* **Insight:** Confirms flat comfort-zone consumption below `24°C`, sharp linear cooling growth above `24°C` (`CDD24 R² = 0.402` post-break), and recurring summer/monsoon/winter seasonal cycles.

---

## Stage 3 — All Tested Algorithms Across Horizons (`1d` to `365d`)
![Algorithm Comparison Across Horizons](../images/analytics/03_algorithm_comparison_horizons.png)

### Verified Holdout Benchmark Table (`horizon_model_comparison.csv`)

| Horizon | Best Model | Best WAPE (%) | Ridge WAPE | LightGBM WAPE | HistGB WAPE | CatBoost WAPE | Extra Trees WAPE | Ensemble Mean WAPE |
|---|---|---|---|---|---|---|---|---|
| **1 day** | **Ridge** | **2.964%** | 2.964% | 4.835% | 5.120% | 5.810% | 6.450% | 4.731% |
| **3 days** | **Ridge** | **3.815%** | 3.815% | 7.614% | 7.161% | 7.254% | 8.238% | 6.362% |
| **7 days** | **Level × Shape** | **3.767%** | 4.444% | 7.913% | 7.623% | 7.572% | 8.458% | 6.761% |
| **14 days** | **Level × Shape** | **4.377%** | 4.782% | 7.790% | 7.455% | 7.704% | 8.009% | 6.776% |
| **30 days** | **Level × Shape** | **5.579%** | 5.734% | 7.728% | 7.403% | 8.098% | 8.385% | 7.200% |
| **90 days** | **Ridge** | **6.203%** | 6.203% | 7.933% | 7.449% | 8.253% | 8.372% | 7.439% |
| **180 days** | **Ridge** | **6.777%** | 6.777% | 8.123% | 7.683% | 8.285% | 8.206% | 7.563% |
| **365 days** | **Ridge** | **6.530%** | 6.530% | 7.824% | 7.656% | 7.902% | 8.072% | 7.384% |

* **Why Ridge Wins at `h=1`:** Continuous L2 regularization captures strong `lag_1` persistence smoothly (`-0.17 MU` bias), whereas tree ensembles suffer boundary step bias (`-1.56` to `-2.50 MU/day`) on upward-trending post-break regimes.
* **Why Level × Shape Wins at `h=7–30`:** Forecasting weekly energy volume independently from day-of-week shape eliminates daily oscillation once short lags disappear.

---

## Stage 4 — Peak Capacity (`MW`) & Cost-Sensitive Alert Classifiers
![Peak MW Tracking and Peak Alert Classifiers](../images/analytics/04_peak_mw_and_peak_alerts.png)
* **Peak MW (`peak_mw_model_comparison.csv`):** Ridge (`3.06% WAPE`, `68.9 MW MAE`) outperforms Ensemble (`5.60%`), LightGBM (`6.00%`), Extra Trees (`7.19%`), and CatBoost (`7.20%`).
* **Peak-Day Alerts (`peak_alert_metrics.csv`):** XGBoost (`thr=0.57`) delivers **`86.0% Recall`**, **`74.14% Precision`**, **`87.89% PR-AUC`**, and lowest operational cost (`43.0`) ahead of Random Forest (`49.0`), LightGBM (`54.0`), and Logistic Regression (`56.0`).

---

## Stage 5 — Portfolio Aggregation & Conformal Uncertainty Bounds
![Temporal Aggregation and Conformal Prediction Intervals](../images/analytics/05_aggregation_and_conformal_uncertainty.png)
* **Error Cancellation (`aggregation_comparison.csv`):** Daily (`2.96% WAPE`) → Weekly (`1.44%`) → Monthly (`0.72%`) → Quarterly (`0.60%`).
* **Conformal Calibration:** Restores valid `~80%` empirical P10–P90 coverage on held-out data compared to severely under-covered raw quantiles (`21%–36%`).

---

## Stage 6 — Conditional Long-Term Planning Scenarios (`2026 Q4 – 2027 Q4`)
![Long Range Scenarios 2027](../images/analytics/06_long_term_scenarios_2027.png)
* **Planning Envelope:** Low (`16,643 MU/yr`, `2,646 MW` peak), Base (`17,249 MU/yr`, `2,750 MW` peak), High (`17,676 MU/yr`, `2,827 MW` peak), and Extreme Stress (`18,249 MU/yr`, `2,927 MW` peak).
