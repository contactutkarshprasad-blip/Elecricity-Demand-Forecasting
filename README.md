# Jharkhand Electricity Demand Forecasting System (`Forecasting Tool.`)

An end-to-end **Electricity Demand Forecasting, Grid Analytics, and Executive Decision Support** platform analyzing **13.8 continuous years (5,061 days)** of state-level power grid operations for **Jharkhand, India** (`2013-01-01` to `2026-11-09`).

Built to translate raw utility dispatch logs and multi-zone weather feeds into accurate **multi-horizon energy forecasts (MU)**, **instantaneous peak capacity predictions (MW)**, **early peak-load alerts**, and **risk-calibrated uncertainty intervals**, showcased through an interactive **Forecasting Tool** executive dashboard.

---

## Executive Preview — Final Interactive Dashboard

![Forecasting Tool Executive Overview](images/dashboard/01_executive_overview.png)

---

## Key Verified Results (365-Day Chronological Holdout: `2025-11-10` to `2026-11-09`)

| Forecasting Task | Best Architecture / Model | Primary Metric | Baseline / Benchmark | Impact & Interpretation |
|---|---|---|---|---|
| **Day-Ahead Energy (`h=1`)** | **Ridge Regression (L2)** | **2.96% WAPE** (`1.86 MU RMSE`) | `6.83%` Same-Weekday Baseline | **56.6% error reduction**; virtually unbiased (`-0.17 MU/day`) |
| **Weekly Horizon (`h=7`)** | **Two-Stage Level × Shape** | **3.77% WAPE** (`2.20 MU RMSE`) | `6.76%` Single-Stage Ensemble | Stabilizes 7-day schedules via macro level × daily shape |
| **Fortnightly / Monthly (`h=14, 30`)** | **Two-Stage Level × Shape** | **4.38% (`14d`) / 5.58% (`30d`)** | `6.78% / 7.20%` Ensemble | Eliminates medium-term forecast oscillation |
| **Monthly Billing Reconciliation** | **Bottom-Up Aggregation** | **0.72% Monthly WAPE** | `2.96%` Daily WAPE | Daily errors cancel out (`1.44%` Weekly, `0.60%` Quarterly) |
| **Instantaneous Peak Capacity** | **Dedicated Peak MW Ridge** | **3.06% WAPE** (`68.9 MW MAE`) | `5.60%` Tree Ensemble | Protects substation/peaking limits on `~2,250 MW` grid base |
| **Extreme Peak-Day Alerts** | **Cost-Sensitive XGBoost** | **86.0% Recall / 74.1% Prec.** | Threshold `0.57` (`87.9% PR-AUC`) | Captures `43 of 50` peak days for reserve pre-scheduling |
| **Uncertainty Quantification** | **Split Conformal Intervals** | **~80% Holdout Coverage** | `21%–36%` Raw Quantile Trees | Guarantees statistically valid P10–P90 reserve bounds |

---

## Structured Project Documentation Map

Navigate every stage of the project in clean, plain-English detail:

| Section | Document | What You Will Learn |
|---|---|---|
| **1. Overview** | `README.md` *(This page)* | Architecture summary, verified holdout metrics, and quick-start instructions |
| **2. How It Was Built** | [Data Collection & Enrichment Guide](docs/01_How_It_Was_Built_Data_Collection_and_Enrichment.md) | Step-by-step walk-through of scraping `6,280` NLDC PDFs, anomaly auditing, March 2024 break diagnosis, 4-zone weather weighting, and anti-leakage features |
| **3. Deep Dive into Analytics** | [Analytics Deep Dive & KPI Framework](docs/02_Analytics_Deep_Dive_and_KPIs.md) | Plain-English bullet breakdown of every chart: *what it shows → what it means → what was found → how it drives utility KPIs* |
| **4. Codebase & Security** | [`src/`](src/) & [Security Policy](SECURITY.md) | Curated, vulnerability-free pipeline scripts and localhost-hardened web dashboard |
| **4b. Analytics & Algorithms** | [Stage Analytics & Algorithms Gallery](docs/03_Stage_Analytics_and_Algorithms_Gallery.md) | Visual stage-by-stage gallery comparing every tested algorithm (`Ridge`, `Level×Shape`, `HistGB`, `LightGBM`, `CatBoost`, `Extra Trees`, `XGBoost`) |
| **5. Final Result** | [Final Dashboard Showcase](docs/04_Final_Dashboard_Showcase.md) | Complete visual tour of all tabs in the **Forecasting Tool** dashboard (Executive Light & Dark Boardroom modes) |

---

## End-to-End System Pipeline

```text
6,280 NLDC Daily PDFs + CEA Monthly Balances + ERA5 Hourly Weather
        │
        ▼
[1. Data Ingestion & Cleaning] ──► Continuous 5,061-day index (zero missing dates)
        │                          Clamped 4 negative 2018 UI ledger artifacts
        ▼
[2. Data Enrichment]           ──► 4-station weighted weather (Ranchi/JSR/Bokaro/North)
        │                          CDD24, 7-day inertia, lunisolar festival windows
        ▼
[3. Structural Break Handling] ──► March 2024 +15.0% jump verified via CEA (88.3%→99.1%)
        │                          Variant A (step dummy) vs Variant B (sensitivity)
        ▼
[4. Anti-Leakage Modeling]     ──► Horizon-shifted lags (lag >= h) across h = 1..365d
        │                          Ridge (h=1,3), Level×Shape (h=7–30), XGBoost Alerts
        ▼
[5. Calibration & Dashboard]   ──► Split Conformal P10–P90 (~80% coverage)
                                   Forecasting Tool Web UI (127.0.0.1:8085)
```

---

## Quick Start — Launch the Dashboard Locally

This repository ships with the lightweight, verified JSON data feeds (`data/dashboard_data/`) and zero external framework dependencies so you can inspect the interactive dashboard in under 10 seconds:

```bash
# 1. Clone the repository
git clone https://github.com/contactutkarshprasad-blip/Electricity-Demand-Forecasting.git
cd Electricity-Demand-Forecasting

# 2. Launch the hardened local dashboard server
python src/dashboard/serve_dashboard.py

# 3. Open in your browser
# http://127.0.0.1:8085
```

*(Optional: Install full ML pipeline libraries with `pip install -r requirements.txt` to re-run feature generation or model evaluation scripts under `src/pipeline/`.)*

---

## Repository Structure

```text
├── README.md                                  # 1. Executive project overview
├── SECURITY.md                                # Code hygiene & security hardening summary
├── requirements.txt                           # Python ML & analytics dependencies
├── .gitignore                                 # Excludes raw 4.3GB archives, secrets, and binaries
├── docs/
│   ├── 01_How_It_Was_Built_Data_Collection_and_Enrichment.md   # 2. Build & enrichment steps
│   ├── 02_Analytics_Deep_Dive_and_KPIs.md                      # 3. Simple-English KPI & insight guide
│   ├── 03_Stage_Analytics_and_Algorithms_Gallery.md            # 4b. Visual analytics & algorithms
│   └── 04_Final_Dashboard_Showcase.md                          # 5. Final dashboard visual walkthrough
├── src/
│   ├── pipeline/                              # Curated, portable ML & analytics pipeline scripts
│   └── dashboard/                             # Threaded local server, UI (index.html), & tests
├── data/
│   ├── dashboard_data/                        # Verified JSON feeds powering the interactive UI
│   └── evaluation_summaries/                  # Holdout CSV benchmarks for all models & horizons
└── images/
    ├── analytics/                             # High-resolution stage & algorithm benchmark plots
    └── dashboard/                             # Screenshots of the final Forecasting Tool UI
```
