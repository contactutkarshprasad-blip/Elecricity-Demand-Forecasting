"""
05_build_demand_features.py
Implements Phase 6 & Phase 7:
  - Phase 6: Build Leakage-Safe Demand Features across HORIZONS = [1, 3, 7, 14, 30, 90, 180, 365]
  - Annual Fourier Seasonality (K = 3, 4, 6 harmonics)
  - Enriched Jharkhand Festival Features (pre-festival, event day, post-festival, duration, industrial disruption)
  - Phase 7: Integration of Economic & Industrial Drivers (monthly_economic_drivers.csv) with publication lag rules.

Critical Leakage-Safe Rule:
  For horizon h at target date T (forecast origin = T - h):
  Every demand lag must satisfy lag >= h.
  All rolling features (7d, 14d, 28d, 56d means, medians, std, growth) are computed using observations strictly <= T - h.

Outputs:
  - Data set/Processed/monthly_economic_drivers.csv
  - Data set/Processed/festival_calendar.csv
  - Data set/Final/ml/features/features_h{h}.csv (for each horizon)
  - Notes/Research/feature_engineering_dictionary.md
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime

MAIN_DIR = os.environ.get("JDF_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
TARGETS_PATH = os.path.join(MAIN_DIR, "Data set", "Processed", "master_targets.csv")
WEATHER_PATH = os.path.join(MAIN_DIR, "Data set", "Processed", "weather_daily_state.csv")
FESTIVALS_PATH = os.path.join(MAIN_DIR, "Data set", "Processed", "jharkhand_festival_calendar.csv")
DRIVERS_FIXED_PATH = os.path.join(MAIN_DIR, "Data set", "Processed", "monthly_drivers_fixed.csv")
ML_FEATURES_DIR = os.path.join(MAIN_DIR, "Data set", "Final", "ml", "features")
os.makedirs(ML_FEATURES_DIR, exist_ok=True)
OUT_DIR = os.path.join(MAIN_DIR, 'Outputs', 'Data_Quality'); os.makedirs(OUT_DIR, exist_ok=True)
RESEARCH_DIR = os.path.join(MAIN_DIR, "Notes", "Research")
os.makedirs(RESEARCH_DIR, exist_ok=True)

HORIZONS = [1, 3, 7, 14, 30, 90, 180, 365]

def build_features():
    print("Loading base tables...")
    df_tgt = pd.read_csv(TARGETS_PATH)
    df_tgt['date'] = pd.to_datetime(df_tgt['date'])
    df_tgt = df_tgt.sort_values('date').reset_index(drop=True)
    
    df_w = pd.read_csv(WEATHER_PATH)
    df_w['date'] = pd.to_datetime(df_w['date'])
    
    df_fest = pd.read_csv(FESTIVALS_PATH)
    df_fest['date'] = pd.to_datetime(df_fest['date'])
    
    df_econ = pd.read_csv(DRIVERS_FIXED_PATH)
    df_econ['month'] = pd.to_datetime(df_econ['month'])
    
    # 1. Prepare and Save Processed Economic Drivers with Publication Lag
    # In India, Eight Core Industries (ICI) data is published on the last working day of the following month (lag = 1 month).
    # GST data for month M is published on the 1st of month M+1 (lag = 1 month).
    print("Preparing monthly_economic_drivers.csv with publication lag rules...")
    df_econ['publication_date'] = df_econ['month'] + pd.DateOffset(months=1) + pd.offsets.MonthEnd(0)
    df_econ['data_source'] = "Office of Economic Adviser (DPIIT) / Ministry of Finance"
    df_econ.to_csv(os.path.join(MAIN_DIR, "Data set", "Processed", "monthly_economic_drivers.csv"), index=False)
    
    # Merge economic drivers onto daily dataframe using strictly published date
    df_tgt['month_start'] = df_tgt['date'].dt.to_period('M').dt.to_timestamp()
    # Lag economic features by at least 2 calendar months to guarantee no operational leakage
    df_econ_lagged = df_econ[['month', 'ici_overall', 'ici_coal', 'ici_steel', 'ici_cement', 'gst_jh_rs_cr_adj']].copy()
    df_econ_lagged['match_month'] = df_econ_lagged['month'] + pd.DateOffset(months=2)
    df_tgt = pd.merge(df_tgt, df_econ_lagged.drop(columns=['month']), left_on='month_start', right_on='match_month', how='left')
    df_tgt = df_tgt.drop(columns=['month_start', 'match_month'])
    
    # 2. Enrich Festival Calendar Features
    print("Enriching festival calendar features...")
    # Add pre-festival days (-3, -2, -1) and post-festival days (+1, +2)
    fest_indicator = df_fest['jh_festival_any'].values
    n = len(fest_indicator)
    
    pre_fest_3d = np.zeros(n, dtype=int)
    post_fest_2d = np.zeros(n, dtype=int)
    
    for i in range(n):
        if i + 3 < n and any(fest_indicator[i+1 : i+4] == 1):
            pre_fest_3d[i] = 1
        if i - 2 >= 0 and any(fest_indicator[i-2 : i] == 1):
            post_fest_2d[i] = 1
            
    df_fest['pre_festival_3d'] = pre_fest_3d
    df_fest['post_festival_2d'] = post_fest_2d
    
    # Industrial disruption score:
    # Major holidays (Diwali, Chhath, Durga Puja, Holi) cause notable factory shutdowns
    df_fest['industrial_disruption_flag'] = (
        (df_fest['diwali_block'] == 1) | 
        (df_fest['durga_puja_days'] == 1) | 
        (df_fest['chhath_days'] == 1) | 
        (df_fest['holi_jh'] == 1)
    ).astype(int)
    
    df_fest.to_csv(os.path.join(MAIN_DIR, "Data set", "Processed", "festival_calendar.csv"), index=False)
    
    # Merge festivals and weather onto master target frame
    base_df = pd.merge(df_tgt, df_fest, on='date', how='left')
    base_df = pd.merge(base_df, df_w, on='date', how='left')
    
    # 3. Calendar & Fourier Seasonality (K=3, 4, 6)
    print("Computing calendar and Fourier harmonics...")
    base_df['day_of_year'] = base_df['date'].dt.dayofyear
    base_df['day_of_week'] = base_df['date'].dt.dayofweek
    base_df['is_weekend'] = base_df['day_of_week'].isin([5, 6]).astype(int)
    base_df['month'] = base_df['date'].dt.month
    base_df['year'] = base_df['date'].dt.year
    
    # Trend index (days from 2013-01-01)
    base_df['trend_days'] = (base_df['date'] - pd.to_datetime('2013-01-01')).dt.days
    
    # Annual Fourier Terms (K=6)
    doy = base_df['day_of_year'].values
    for k in [1, 2, 3, 4, 5, 6]:
        base_df[f'sin_annual_k{k}'] = np.sin(2 * np.pi * k * doy / 365.25)
        base_df[f'cos_annual_k{k}'] = np.cos(2 * np.pi * k * doy / 365.25)
        
    # Structural break indicator (March 2024 step)
    base_df['break_mar2024_step'] = (base_df['date'] >= pd.to_datetime('2024-03-01')).astype(int)

    # 4. Generate Horizon-Specific Leakage-Safe Feature Sets
    print("Generating leakage-safe feature matrices for each horizon...")
    # Base demand series for lags
    demand_series = base_df['target_b_demand_mu'].copy()
    
    feature_meta = []
    
    for h in HORIZONS:
        print(f"  Building feature set for Horizon h = {h} days...")
        hdf = base_df.copy()
        hdf['h'] = h
        
        # Valid demand lags for horizon h: all lag offsets must be >= h
        candidate_lags = [1, 2, 3, 7, 14, 21, 28, 56, 91, 182, 364]
        valid_lags = [l for l in candidate_lags if l >= h]
        
        # Always include the nearest available observation (lag h)
        if h not in valid_lags:
            valid_lags = [h] + valid_lags
        valid_lags = sorted(list(set(valid_lags)))
        
        for lag in valid_lags:
            hdf[f'demand_lag_{lag}'] = demand_series.shift(lag)
            
        # Horizon-specific rolling stats computed on demand_lag_h (the most recent available data at forecast origin)
        origin_demand = demand_series.shift(h)
        hdf[f'roll_mean_7d_h{h}'] = origin_demand.rolling(7, min_periods=3).mean()
        hdf[f'roll_median_7d_h{h}'] = origin_demand.rolling(7, min_periods=3).median()
        hdf[f'roll_mean_14d_h{h}'] = origin_demand.rolling(14, min_periods=5).mean()
        hdf[f'roll_median_14d_h{h}'] = origin_demand.rolling(14, min_periods=5).median()
        hdf[f'roll_mean_28d_h{h}'] = origin_demand.rolling(28, min_periods=10).mean()
        hdf[f'roll_median_28d_h{h}'] = origin_demand.rolling(28, min_periods=10).median()
        hdf[f'roll_mean_56d_h{h}'] = origin_demand.rolling(56, min_periods=15).mean()
        hdf[f'roll_std_28d_h{h}'] = origin_demand.rolling(28, min_periods=10).std()
        
        # Growth ratios
        hdf[f'growth_28d_h{h}'] = origin_demand / (demand_series.shift(h + 28) + 1e-4)
        hdf[f'growth_91d_h{h}'] = origin_demand / (demand_series.shift(h + 91) + 1e-4)
        hdf[f'yoy_ratio_h{h}'] = origin_demand / (demand_series.shift(h + 364) + 1e-4)
        
        # Save horizon feature table
        h_out_path = os.path.join(ML_FEATURES_DIR, f"features_h{h}.csv")
        hdf.to_csv(h_out_path, index=False)
        
        feature_meta.append({
            'horizon_days': h,
            'total_rows': len(hdf),
            'total_columns': len(hdf.columns),
            'min_lag_used': min(valid_lags),
            'lags_included': str(valid_lags),
            'file_path': os.path.relpath(h_out_path, MAIN_DIR)
        })
        
    df_fmeta = pd.DataFrame(feature_meta)
    df_fmeta.to_csv(os.path.join(OUT_DIR, "feature_matrix_inventory.csv"), index=False)
    print("Saved feature_matrix_inventory.csv")
    
    # 5. Documentation
    doc_md = f"""# FEATURE ENGINEERING & DATA DICTIONARY

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**Feature Matrices:** `Data set/Final/ml/features/features_h{{1, 3, 7, 14, 30, 90, 180, 365}}.csv`  

---

## 1. Mathematical Guarantee Against Data Leakage
For any direct multi-horizon forecast with lead time $h$ days issued at origin date $T$ targeting date $T + h$:
1. **Lags:** Only historical demand observations $Y_{{t - \\ell}}$ with $\\ell \\ge h$ are admitted.
2. **Rolling Statistics:** All rolling aggregations (means, medians, standard deviations, growth ratios) are calculated strictly over the window $[Y_{{T}}, Y_{{T-1}}, \\dots, Y_{{T-W}}]$, shifted by $h$ relative to target date $T+h$.
3. **No Target Contamination:** No future demand or future rolling values enter the feature vector.

---

## 2. Feature Groups Summary
- **Horizon Lags:** Horizon-shifted demand history ($h, h+1, h+7, \\dots$).
- **Thermal & Weather Features:** `cdd_24`, `cdd_21`, `cdd_26`, `temp_mean_3d`, `temp_mean_7d`, `heat_index_c`, `heavy_rain_flag`.
- **Calendar & Seasonality:** Annual Fourier pairs ($K=1$ to $6$), Day-of-week, Weekend indicator, Month, Trend days.
- **Jharkhand Festivals:** Pre-festival 3d, Event day, Post-festival 2d, `industrial_disruption_flag` (Diwali, Chhath, Durga Puja, Holi).
- **Economic Drivers:** Coal index (`ici_coal`), Steel index (`ici_steel`), Cement (`ici_cement`), Overall ICI (`ici_overall`), adjusted GST (`gst_jh_rs_cr_adj`), strictly lagged by 2 months to honor publication lag.
"""
    with open(os.path.join(RESEARCH_DIR, "feature_engineering_dictionary.md"), "w", encoding="utf-8") as f:
        f.write(doc_md)
    print("Saved feature_engineering_dictionary.md successfully.")

if __name__ == "__main__":
    build_features()
