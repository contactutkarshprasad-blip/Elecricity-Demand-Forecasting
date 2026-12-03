"""
run_pipeline.py
Master execution orchestrator for the Jharkhand Electricity Demand Forecasting System.

Can be run in full batch mode or modular step mode:
  python run_pipeline.py --mode full
  python run_pipeline.py --step audit
  python run_pipeline.py --step targets
  python run_pipeline.py --step validate
  python run_pipeline.py --step break
  python run_pipeline.py --step weather
  python run_pipeline.py --step features
  python run_pipeline.py --step baselines
  python run_pipeline.py --step train
  python run_pipeline.py --step aggregate
  python run_pipeline.py --step intervals
  python run_pipeline.py --step peak_alerts
  python run_pipeline.py --step peak_mw
  python run_pipeline.py --step scenarios
  python run_pipeline.py --step ensemble
  python run_pipeline.py --step monitor
  python run_pipeline.py --step report
"""

import os
import sys
import argparse
import subprocess
from datetime import datetime

MAIN_DIR = os.environ.get("JDF_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
CODE_DIR = os.path.dirname(os.path.abspath(__file__))

STEPS = [
    ("audit", "00_project_audit.py", "Phase 0: Project Audit & Inventory"),
    ("baseline", "00_freeze_baseline.py", "Phase 1: Freeze Existing Baseline"),
    ("targets", "01_build_targets.py", "Phase 2: Build & Validate Targets A, B, C"),
    ("validate", "02_validate_master.py", "Phase 3: Master Data Quality Validation"),
    ("break", "03_test_structural_break.py", "Phase 4: March 2024 Break Analysis"),
    ("weather", "04_build_weather_system.py", "Phase 5: Regional Weather System"),
    ("features", "05_build_demand_features.py", "Phase 6 & 7: Feature Engineering & Economic Drivers"),
    ("baselines", "06_run_baselines.py", "Phase 8: Statistical Baselines"),
    ("train", "07_train_horizon_models.py", "Phase 9 & 10: Multi-Horizon & Level-Shape Models"),
    ("aggregate", "08_aggregate_and_reconcile.py", "Phase 11: Aggregation & Hierarchical Reconciliation"),
    ("intervals", "09_calibrate_intervals.py", "Phase 12: Prediction Interval Calibration"),
    ("peak_alerts", "10_peak_day_alerts.py", "Phase 13: Peak-Day Classification Alerts"),
    ("peak_mw", "11_peak_mw_forecast.py", "Phase 14: Dedicated Peak MW Forecasting"),
    ("scenarios", "12_long_range_scenarios.py", "Phase 16: Long-Range Macro Scenarios"),
    ("ensemble", "13_ensemble_optimizer.py", "Phase 17: Out-of-Sample Ensemble Optimization"),
    ("monitor", "14_monitoring_and_drift.py", "Phase 19: Drift Diagnostics & Health Checks"),
    ("report", "15_generate_final_deliverables.py", "Phase 20: Final Reports & Excel Packaging")
]

def run_step(script_name, description):
    print(f"\n{'='*70}\n[PIPELINE STEP] {description}\n{'='*70}")
    script_path = os.path.join(CODE_DIR, script_name)
    start_t = datetime.now()
    res = subprocess.run([sys.executable, script_path], cwd=MAIN_DIR, capture_output=True, text=True)
    duration = (datetime.now() - start_t).total_seconds()
    
    if res.stdout:
        print(res.stdout)
    if res.stderr:
        print(f"[STDERR]\n{res.stderr}")
        
    if res.returncode != 0:
        print(f"FAILED: Step {script_name} exited with error code {res.returncode}")
        return False
    else:
        print(f"SUCCESS: Step {script_name} completed in {duration:.1f}s")
        return True

def main():
    parser = argparse.ArgumentParser(description="Jharkhand Electricity Demand Forecasting Pipeline Runner")
    parser.add_argument("--mode", choices=["full", "step"], default="full", help="Execution mode")
    parser.add_argument("--step", choices=[s[0] for s in STEPS], help="Individual step name when mode=step")
    args = parser.parse_args()
    
    print(f"Starting Jharkhand Electricity Demand Forecasting Pipeline [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]...")
    
    if args.mode == "step":
        matched = [s for s in STEPS if s[0] == args.step]
        if not matched:
            print(f"Unknown step: {args.step}")
            sys.exit(1)
        step_id, script_name, desc = matched[0]
        success = run_step(script_name, desc)
        if not success:
            sys.exit(1)
    else:
        # Full pipeline execution
        print(f"Running full automated pipeline across all {len(STEPS)} modules...")
        for step_id, script_name, desc in STEPS:
            success = run_step(script_name, desc)
            if not success:
                print(f"Pipeline stopped due to failure at {script_name}")
                sys.exit(1)
                
    print(f"\nAll pipeline operations finished successfully at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}.")

if __name__ == "__main__":
    main()
