# 2. How This Project Was Built: Data Collection & Data Enrichment

This guide explains **in plain, simple English** how the Jharkhand Electricity Demand Forecasting project was built from raw unorganized government PDFs into an accurate, audit-verified forecasting system.

---

## Step 1 — Collecting the Raw Operational Data
* **What was collected:** Daily Power Supply Position (PSP) operational reports published by **Grid-India / NLDC** (National Load Despatch Centre), covering **6,280 daily candidate PDFs** across nearly 14 years (`2013-01-01` to `2026-11-09`).
* **Why PDFs needed engineering:** Operational reports are not released as clean Excel spreadsheets. Over 13.8 years, the table layouts, column names (`Jharkhand`, `JHKD`, `JHARKHAND SYSTEM`), and formatting changed multiple times.
* **How it was extracted:** Automated Python PDF scrapers (`pdfplumber` / regex parsers) read regional Eastern Grid tables to extract three daily metrics:
  * **Energy Met (MU):** Total electrical energy physically delivered to consumers over 24 hours.
  * **Energy Shortage (MU):** Energy requested by consumers that could not be supplied (load shedding).
  * **Peak Demand Met (MW):** Highest instantaneous power demand during the day.
* **Cross-verification source:** Official monthly power balance tables from the **Central Electricity Authority (CEA)** were collected alongside NLDC daily files to audit long-term reporting consistency.

---

## Step 2 — Cleaning, Deduplication & Anomaly Auditing
* **Zero missing dates:** Constructed an unbroken calendar timeline of **5,061 consecutive days** (`2013-01-01` to `2026-11-09`) with zero missing calendar rows.
* **Resolving duplicate dates:** Older archive batches sometimes contained both a preliminary operational report and a revised commercial settlement report for the same date. The pipeline prioritized finalized reports to remove all duplicate dates.
* **Target formulation (Targets A, B, and C):**
  * **Target A (`Energy Met`):** Pure observed electricity supplied (`4,917` valid non-zero days).
  * **Target B (`Energy Met + Valid Shortage`):** Our primary **unconstrained operational demand target**—if supply had been cut due to coal shortages, Target A drops artificially, whereas Target B reflects true consumer demand.
  * **Target C (`Known-Shortage-Only`):** Strictly verified post-2017 subset (`3,341` days) where shortage reporting is completely confirmed.
* **Catching the 2018 negative shortage bug:** Auditing raw data uncovered **4 days in Sep/Oct 2018** with negative shortage numbers. Checking the original PDFs proved these were **regional unscheduled interchange (UI) grid accounting returns**, not physical negative load shedding. They were safely **clamped to zero** in Target B.
* **Keeping real extreme weather events:** Sharp drops during **Cyclone Phailin (2013)** and **Cyclone Yaas (2021)** were verified against historical grid outage events and **kept intact** rather than deleted as outliers.

---

## Step 3 — Diagnosing the March 2024 Structural Break (+15% Jump)
* **What happened:** On **March 1, 2024**, Jharkhand’s recorded daily demand jumped overnight by **+15.0%** (`+27.3%` year-over-year growth vs. only `+7.2%` in neighboring Bihar).
* **Why blindly training ML fails here:** A machine learning model trained across this sudden jump mistakes a one-time measurement change for massive consumer growth and starts overpredicting future demand.
* **How it was proved:** Cross-checking NLDC daily numbers against official CEA monthly state totals showed that NLDC captured **88.3%** of CEA state volume in FY23-24, then suddenly jumped to **99.1%** in FY24-25. This strongly supports an **administrative telemetry boundary expansion** (incorporating embedded Damodar Valley Corporation / DVC industrial command loads into state reporting).
* **Two-variant handling:**
  * **Variant A (Production Reference):** Preserves true recorded ground truth and adds an explicit step flag `I(date >= 2024-03-01)` so models separate the boundary shift from real demand behavior.
  * **Variant B (Sensitivity Check Only):** Scales pre-March 2024 numbers by `1.11×` to test historical counterfactuals without treating synthetic scaling as verified truth.

---

## Step 4 — Data Enrichment (Turning Dates & Weather into Predictive Signals)
Raw demand numbers alone cannot explain *why* electricity usage spikes tomorrow. The dataset was enriched to **64 structured features**:

* **1. Time-Zone Corrected Weather (`UTC → IST`):**
  * Hourly **ERA5 atmospheric reanalysis** weather data starts in UTC. Every timestamp was shifted by **+5 hours 30 minutes** to Indian Standard Time (IST) before calculating daily averages, highs, lows, humidity, and rainfall so morning weather aligns with the right billing day.
* **2. Population & Load-Weighted 4-Zone Weather Index:**
  * Ranchi sits on a cooler plateau (`650m` elevation), while industrial **Jamshedpur** and **Bokaro/Dhanbad** sit in hotter plains. Using Ranchi weather alone misrepresents state demand.
  * We built a weighted weather index reflecting state electricity load distribution:
    * **Ranchi:** `32%` | **Jamshedpur:** `28%` | **Dhanbad / Bokaro:** `22%` | **North Jharkhand:** `18%`
* **3. Non-Linear Cooling Physics (`CDD24` & Thermal Inertia):**
  * Electricity demand stays flat between `18°C` and `24°C`, then surges sharply when air conditioners and coolers turn on.
  * Engineered **Cooling Degree Days Base 24°C (`CDD24 = max(temp_mean - 24, 0)`)** and **7-Day Thermal Inertia (`temp_mean_7d`)** to capture heat built up inside concrete buildings across multi-day heatwaves.
* **4. Cyclical Calendar Harmonics (`sin / cos`):**
  * Instead of plain month integers (`1` to `12`, where December `12` looks mathematically far from January `1`), dates were encoded using `sin` and `cos` circles so Sunday flows smoothly into Monday and December flows into January.
* **5. Jharkhand Lunisolar Festival Windows:**
  * Major regional festivals (**Chhath Puja, Durga Puja, Diwali, Holi, Eid, Sarhul**) shift dates every year on the Gregorian calendar and shut down heavy steel/mining plants (causing **15%–25% demand drops**).
  * Created explicit **3-day pre-festival ramp-down** and **2-day post-festival recovery** flags.
* **6. Macroeconomic Sanity Audits:**
  * Audited state GST and Core Industries indices (applying mandatory 2-month publication lags) and flagged a May 2025 GST definition discontinuity (`+22%` shift) so spurious policy shifts did not distort forecasts.

---

## Step 5 — Strict Anti-Leakage Engineering (`lag >= h`)
* **Preventing future cheating:** If you want to forecast **7 days ahead** (`h = 7`), you do **not** know yesterday’s demand (`lag_1`) at forecast time!
* **How it was enforced:** Built **8 separate horizon feature matrices** (`features_h1.csv` through `features_h365.csv`) guaranteeing mathematically that every demand lag satisfies **`lag >= h`** and every rolling average uses strictly historical pre-origin data.
