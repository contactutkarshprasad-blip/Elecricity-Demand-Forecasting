# 3. Deep Dive into Analytics & KPIs (Plain-English Guide)

This document breaks down **every single analytical component and dashboard KPI** in simple bullet points: what it shows, what it means, what we discovered, how we turn it into utility KPIs, and how it is showcased.

---

## 1. Historical Electricity Trajectory & March 2024 Break
* **What it shows:** Daily electricity consumed across Jharkhand from **2013 to 2026 (`5,061` days)** smoothed with 7-day and 30-day moving averages.
* **What it means:** Tracks both long-term economic electrification (`~22 MU/day` in 2013 rising past `42 MU/day` in 2026) and short-term industrial/seasonal cycles.
* **What we found:**
  * On **March 1, 2024**, recorded daily demand jumped **+15.0%** overnight without a sudden heatwave or factory opening.
  * Reconciling against official CEA state data proved NLDC reporting coverage jumped from **88.3% to 99.1%** due to integrating embedded DVC industrial areas.
* **How we interpret & use it as a KPI:**
  * **KPI:** *Latest Daily Energy Met (`41.3 MU/day`)* & *Grid Briefing Banner (`+4.8% vs trailing 30d baseline`)*.
  * **Utility Decision:** Prevents dispatchers and ML models from mistaking the 2024 reporting expansion for runaway physical growth, saving utilities from over-purchasing expensive thermal fuel.
* **How it is showcased:** Interactive **Historical Explorer** date picker (inspecting any single date from `2013-01-01` to `2026-11-09` with instant zoom presets).

---

## 2. Weather Sensitivity & Cooling Degree Days (`CDD24`)
* **What it shows:** A scatter plot of daily temperature vs. electricity demand alongside average consumption for every month (`Jan`–`Dec`).
* **What it means:** Reveals exactly how weather physically drives power usage across Jharkhand’s domestic and industrial zones.
* **What we found:**
  * Demand forms a clear **non-linear U / hockey-stick curve**: demand stays fairly flat near comfortable temperatures (`15°C–24°C`), then climbs rapidly above **`24°C`** as fans, coolers, and ACs run nonstop.
  * Once the 2024 regime shift is separated, **Cooling Degree Days (`CDD24`) explains `40.2%` of post-break daily variance (`r = +0.634`)**.
  * Demand peaks in **May–June**, drops during **July–August monsoon cooling**, and hits its lowest point in **November–February**.
* **How we interpret & use it as a KPI:**
  * **KPI:** *CDD24 Strength (`R² = 0.402`)*, *4-Zone Spatial Weights*, and *7-Day Thermal Inertia*.
  * **Utility Decision:** Alerts planners early during multi-day summer heatwaves when concrete buildings store heat and push cooling loads higher for consecutive nights.
* **How it is showcased:** Side-by-side **Weather Scatter Curve** and **Monthly Seasonality Bar Chart** in the *Weather Analytics* tab.

---

## 3. Day-Ahead Forecasting (`h=1`) — Why Simple Ridge Beat Tree Ensembles
* **What it shows:** Out-of-sample error comparison (`WAPE`, `MAPE`, `RMSE`, `Bias`) across 6 algorithms (`Ridge`, `LightGBM`, `Histogram GB`, `CatBoost`, `Extra Trees`, and `Ensemble Mean`) over a clean 365-day holdout test.
* **What it means:** Tests which algorithm actually predicts tomorrow’s energy volume most accurately without lookahead leakage.
* **What we found:**
  * **Ridge Regression achieved `2.96% WAPE` (`1.86 MU RMSE`)** with nearly zero bias (`-0.17 MU/day`).
  * Compared to the utility's simple **Same-Weekday Naive Baseline (`6.83% WAPE`)**, Ridge delivers a **`56.6%` error reduction**.
  * Surprisingly, complex tree models (`Extra Trees 6.45%`, `CatBoost 5.81%`, `LightGBM 4.84%`) and even the equal-weight ensemble (`4.73%`) performed **worse** than Ridge alone because tree splits struggle to extrapolate recent upward demand trends (`-1.56` to `-2.50 MU/day` negative bias).
* **How we interpret & use it as a KPI:**
  * **KPI:** *Day-Ahead Forecast (`42.67 MU/day`)* & *Holdout WAPE (`2.96%` — 56.6% Gain)*.
  * **Utility Decision:** Guides **24-hour unit commitment and day-ahead power exchange (IEX) bidding**. Keeping error below `3.5%` helps avoid heavy CERC frequency deviation penalties.
* **How it is showcased:** Highlighted directly in the **Executive Overview KPI cards** and **Horizon Comparison Bar Chart**.

---

## 4. Medium-Horizon Forecasting (`h=7` to `30` Days) — Level × Shape Decomposition
* **What it shows:** Forecast accuracy as the prediction window extends from **1 day to 7, 14, and 30 days ahead**.
* **What it means:** At `h=7+` days, you no longer have yesterday’s demand lag, and daily weather forecasts lose precision—single-stage models start drifting.
* **What we found:**
  * Splitting the task into **Two Stages (`Level × Shape`)** — Stage 1 forecasts the **macro weekly total energy level**, and Stage 2 distributes it across **micro weekday/weekend shares** — reduced 7-day WAPE from **`6.76%` (single-stage ensemble) down to `3.77%`**, beating every single-stage model through day 30 (`4.38%` at 14d, `5.58%` at 30d).
* **How we interpret & use it as a KPI:**
  * **KPI:** *Horizon Selector (`1d / 3d / 7d / 14d`)* & *Deviation vs. 14d Baseline (`Normal / Warning / Critical`)*.
  * **Utility Decision:** Supports **weekly coal dispatch, generator maintenance scheduling, and fortnightly fuel planning**.
* **How it is showcased:** Interactive dropdown in *Live Demand Forecast* dynamically updating P50 values and threshold badges.

---

## 5. Portfolio Error Cancellation (Daily → Weekly → Monthly Sums)
* **What it shows:** Forecast WAPE when daily predictions are summed into weekly, monthly, and quarterly energy totals.
* **What it means:** Over-predictions on one day naturally balance out slight under-predictions on another day within the same month.
* **What we found:** Error drops cleanly from **`2.96%` Daily** → **`1.44%` Weekly** → **`0.72%` Monthly** → **`0.60%` Quarterly**.
* **How we interpret & use it as a KPI:**
  * **KPI:** *Sub-1% Monthly Reconciliation Error (`0.72% WAPE`)*.
  * **Utility Decision:** Gives utility finance and procurement teams high confidence in **monthly power purchase budgeting and tariff planning**.
* **How it is showcased:** Highlighted in *Data & Methodology* governance cards and *Stage 5A* analytics visuals.

---

## 6. Instantaneous Peak Capacity (`MW`) vs. Daily Energy (`MU`)
* **What it shows:** Actual evening grid peak power (`MW`) versus predicted peak capacity across the trailing 90 holdout days.
* **What it means:** **Energy (`MU`)** is the 24-hour total electricity volume (like distance driven in km), while **Peak Power (`MW`)** is the maximum instantaneous draw during evening peak hours (like top speed in km/h). A model built only for daily MU cannot tell dispatchers whether transformers will overload at 7:00 PM.
* **What we found:**
  * A dedicated **Peak MW Ridge model** achieved **`3.06% WAPE` (`68.9 MW MAE`, `91.1 MW RMSE`)** on Jharkhand’s `~2,250 MW` grid base—beating the tree ensemble (`5.60% WAPE`, `126.1 MW MAE`) by nearly half.
* **How we interpret & use it as a KPI:**
  * **KPI:** *Instantaneous Peak MW (`2,254 MW`)* & *Peak MW WAPE (`3.06%` / `68.9 MW MAE`)*.
  * **Utility Decision:** Determines **peaking generator capacity commitment and substation transformer stress readiness**.
* **How it is showcased:** Dedicated **Peak MW Forecast** tab with a 90-day actual-vs-predicted line chart.

---

## 7. Cost-Sensitive Peak-Day Early Warning Alerts
* **What it shows:** Monthly comparison of true extreme peak days (above trailing 90th percentile) versus alerts triggered by our classifier across `365` holdout days.
* **What it means:** In real power grids, **missing an extreme peak blackout costs far more than raising an occasional false alarm**.
* **What we found:**
  * Tuning an **XGBoost classifier** with cost-sensitive weighting (optimal probability threshold **`0.57`**) captured **`43 of 50` real peak days (`86.0% Recall`)** with **`74.1%` Precision**, **`87.9%` PR-AUC**, and the lowest operational penalty score (`43.0`) among all tested classifiers.
* **How we interpret & use it as a KPI:**
  * **KPI:** *Peak Recall (`86.0%`)*, *Alert Precision (`74.1%`)*, and *Operational Cost Score (`43.0`)*.
  * **Utility Decision:** Acts as a **24-hour operational radar**, giving SLDC dispatchers advance warning to line up spinning reserves before evening surges hit.
* **How it is showcased:** **Peak Demand Alerts** tab with monthly bar tracking and classifier benchmark table.

---

## 8. Conformal Uncertainty Intervals & Long-Range Scenarios
* **What it shows:** Shaded **P10–P90 prediction uncertainty bands** on short-term forecasts, plus **2026–2028 quarterly scenarios** under four climate/economic cases.
* **What it means:** Decision-makers need both the expected outcome (`P50`) and realistic worst-case bounds (`P90`), while clearly separating **short-term operational forecasts** from **what-if planning scenarios**.
* **What we found:**
  * Standard quantile tree models severely under-covered real demand (`21%–36%` actual coverage instead of `80%`). Adding **Inductive Split Conformal Calibration** raised empirical holdout coverage to **`~80%`**.
  * Long-range planning scenarios span **`16,643 MU` (Low)**, **`17,249 MU` (Base)**, **`17,676 MU` (High)**, and **`18,249 MU` (Extreme Heatwave Stress)**.
* **How we interpret & use it as a KPI:**
  * **KPI:** *Conformal Interval (`41.47 – 44.31 MU` at `~80% Coverage`)* & *Annual Scenario Envelope*.
  * **Utility Decision:** The `P90` upper bound guides **spinning reserve buffers**, while scenario fans guide **long-term PPA contracts and transmission expansion**.
* **How it is showcased:** Interactive shaded band on *Live Demand Forecast* and grouped scenario bars on *Long-Term Scenarios*.
