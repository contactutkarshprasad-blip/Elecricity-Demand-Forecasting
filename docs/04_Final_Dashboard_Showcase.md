# 5. Final Result — The `Forecasting Tool.` Interactive Dashboard

The entire analytics and forecasting pipeline is delivered through a zero-dependency, localhost-hardened web application (`src/dashboard/serve_dashboard.py` + `src/dashboard/index.html`) designed for utility dispatchers and executive leadership.

---

## 1. Executive Overview (Light & Dark Boardroom Modes)
![Executive Overview Light Mode](../images/dashboard/01_executive_overview.png)
![Executive Overview Dark Boardroom Mode](../images/dashboard/10_executive_overview_dark_mode.png)
* **Top Briefing & KPI Row:** Displays Latest Daily Energy Met (`41.3 MU`), Day-Ahead P50 Forecast (`42.67 MU`), Instantaneous Peak (`2,254 MW`), and Holdout WAPE (`2.96%` — `56.6%` error reduction vs. baseline).
* **45-Day Transition Chart:** Smoothly connects trailing actual energy consumption to forward multi-horizon forecasts and expected baseline reference.
* **Theme Toggle:** One-click switch between clean Executive Light and Dark Boardroom contrast.

---

## 2. Live Multi-Horizon Demand Forecast
![Live Demand Forecast](../images/dashboard/02_live_demand_forecast.png)
* **Interactive Lead Selector:** Switch seamlessly between `1-day`, `3-day`, `7-day`, and `14-day` horizons.
* **Uncertainty & Risk Triggers:** Displays shaded **P10–P90 Conformal Prediction Bounds** (`~80%` calibrated coverage), `+5%` warning threshold line, and color-coded status triggers.

---

## 3. Historical Explorer (Full 5,061-Day Calendar Inspector)
![Historical Explorer](../images/dashboard/03_historical_explorer.png)
* **Inspect Any Target Date (`2013-01-01` to `2026-11-09`):** Picking any date—or clicking quick-jump milestones like `Mar 2024 Break`—instantly reveals Energy Met (`MU`), Clamped Shortage (`MU`), Instantaneous Peak (`MW`), 4-Zone Mean Temperature (`°C`), and `CDD24`.
* **Interactive Zoom Presets:** Toggle between `All 13.8 Years`, `Post-Break Regime (2024–2026)`, `Trailing 365 Days`, and `Trailing 90 Days`.

---

## 4. Weather & Demand Analytics
![Weather Analytics](../images/dashboard/04_weather_analytics.png)
* **Non-Linear Thermal Scatter (`R² = 0.402`):** Visualizes the `24°C` cooling inflection point on post-break observations alongside empirical monthly seasonality bars computed across all `5,061` days.

---

## 5. Model Performance & Benchmarks
![Model Performance](../images/dashboard/05_model_performance.png)
* **Horizon Winner Chart & Filterable Benchmark Tables:** Compares Ridge, Level×Shape, and Tree Ensembles while strictly separating regression metrics (`WAPE`, `MAPE`, `RMSE`, `Bias`) from peak classification metrics (`Recall`, `Precision`, `F1`, `PR-AUC`).

---

## 6. Peak Demand Alerts & Peak MW Capacity
![Peak Demand Alerts](../images/dashboard/06_peak_demand_alerts.png)
![Peak MW Forecast](../images/dashboard/07_peak_mw_forecast.png)
* **Peak Alert Operations:** Tracks real out-of-sample XGBoost alerts (`86.0%` Recall, `74.1%` Precision at threshold `0.57`) month-by-month across `365` holdout days.
* **Peak MW Capacity:** Tracks trailing 90-day instantaneous peak capacity (`3.06% WAPE`, `68.9 MW MAE`) independently from daily MU volume.

---

## 7. Long-Term Scenarios & Data Governance
![Long-Term Scenarios](../images/dashboard/08_long_term_scenarios.png)
![Data Quality and Methodology](../images/dashboard/09_data_and_methodology.png)
* **Conditional Planning Scenarios:** Quarterly and annual outlook envelope (`16,643`–`18,249 MU`) clearly tagged for procurement planning rather than short-term dispatch.
* **Governance Audit Tables:** Displays year-by-year data completeness (`2013`–`2026`) and distribution drift diagnostics (`STABLE`).
