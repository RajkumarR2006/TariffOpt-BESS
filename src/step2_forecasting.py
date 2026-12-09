"""
src/step2_forecasting.py
Trains and evaluates:
  1. Baseline Load Forecaster: LightGBM with symmetric squared-error (MSE) loss
  2. Peak-Aware Load Forecaster: LightGBM with asymmetric pinball (quantile) loss
     in TNERC peak windows (06:00-10:00 & 18:00-22:00) and MSE elsewhere
  3. Solar PV Forecaster: LightGBM with squared-error loss (clamped to 0 at night)

Uses time-ordered splits:
  - Validation Month: October (Month 10) -> tunes peak quantile q*
  - Test Month 1 (High-Solar Summer): April (Month 4)
  - Test Month 2 (Low-Solar Monsoon): November (Month 11)
  - Training Set: All remaining 9 months

Outputs:
  - results/forecast_metrics.csv
  - results/test_predictions_apr.csv & results/test_predictions_nov.csv
  - results/rolling_forecasts_apr.npz & results/rolling_forecasts_nov.npz (96-step rolling matrices)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ==========================================
# 1. PATHS & CONFIGURATION
# ==========================================
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT_DIR / "data" / "dataset_15min.csv"
RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HORIZON_STEPS = 96          # 24 hours at 15-min resolution
QUANTILE_GRID = [0.75, 0.80, 0.85, 0.90]
VAL_MONTH = 10              # October for quantile tuning
TEST_MONTHS = {
    "apr": 4,               # High-solar summer month in Coimbatore
    "nov": 11,              # Low-solar NE monsoon month in Coimbatore
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineers leak-free calendar, lag, and rolling features for 24h-ahead forecasting."""
    feat = pd.DataFrame(index=df.index)

    # Calendar & cyclical encodings
    hour_float = df.index.hour + df.index.minute / 60.0
    dow = df.index.dayofweek
    month = df.index.month

    feat["hour_sin"] = np.sin(2 * np.pi * hour_float / 24.0)
    feat["hour_cos"] = np.cos(2 * np.pi * hour_float / 24.0)
    feat["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    feat["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    feat["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    feat["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    feat["is_weekend"] = (dow >= 5).astype(int)
    feat["is_peak"] = df["is_peak"].astype(int)

    # Multi-day load lags (>= 96 steps so valid across full 24-hr look-ahead horizon)
    for lag_days in [1, 2, 3, 7]:
        steps = lag_days * 96
        feat[f"load_lag_{lag_days}d"] = df["load_kw"].shift(steps)
        feat[f"pv_lag_{lag_days}d"] = df["pv_kw"].shift(steps)

    # Same-hour rolling statistics over past 7 days
    feat["load_roll_mean_7d"] = df["load_kw"].shift(96).rolling(96 * 7, min_periods=96).mean()
    feat["load_roll_std_7d"] = df["load_kw"].shift(96).rolling(96 * 7, min_periods=96).std()
    feat["load_roll_max_7d"] = df["load_kw"].shift(96).rolling(96 * 7, min_periods=96).max()

    # Weather features (lagged/climatological availability)
    feat["temp_lag_1d"] = df["temp_air"].shift(96)
    feat["ghi_lag_1d"] = df["ghi"].shift(96)
    feat["pv_roll_mean_3d"] = df["pv_kw"].shift(96).rolling(96 * 3, min_periods=96).mean()

    feat["target_load"] = df["load_kw"]
    feat["target_pv"] = df["pv_kw"]
    feat["tariff_inr_kwh"] = df["tariff_inr_kwh"]
    feat["tod_period"] = df["tod_period"]

    return feat.dropna().copy()


def train_lgbm(X_train: pd.DataFrame, y_train: pd.Series, objective: str = "regression", alpha: float = 0.5) -> lgb.LGBMRegressor:
    """Trains a regularized LightGBM regressor."""
    params = dict(
        n_estimators=350,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.85,
        subsample=0.85,
        min_child_samples=25,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    if objective == "quantile":
        model = lgb.LGBMRegressor(objective="quantile", alpha=alpha, **params)
    else:
        model = lgb.LGBMRegressor(objective="regression", **params)

    model.fit(X_train, y_train)
    return model


def build_rolling_horizon_matrix(
    df_full: pd.DataFrame,
    pred_series: pd.Series,
    actual_series: pd.Series,
    month_num: int,
    is_pv: bool = False,
) -> np.ndarray:
    """
    Constructs a (N_month_steps, 96) matrix where row i contains the 24-hour forecast
    available at step i, blending short-term persistence correction (first 2 hours)
    with the LightGBM 24h profile so rolling MPC updates smoothly every 15 minutes.
    """
    month_mask = df_full.index.month == month_num
    month_indices = np.where(month_mask)[0]
    n_steps = len(month_indices)
    rolling_mat = np.zeros((n_steps, HORIZON_STEPS), dtype=float)

    pred_vals = pred_series.values
    actual_vals = actual_series.values
    n_total = len(df_full)

    for row_i, global_idx in enumerate(month_indices):
        end_idx = min(global_idx + HORIZON_STEPS, n_total)
        horizon_slice = pred_vals[global_idx:end_idx].copy()
        if len(horizon_slice) < HORIZON_STEPS:
            pad_len = HORIZON_STEPS - len(horizon_slice)
            horizon_slice = np.concatenate([horizon_slice, pred_vals[global_idx : global_idx + pad_len]])

        # Step 0 uses real-time measurement; steps 1..8 decay recent residual smoothly
        if global_idx > 0:
            recent_err = actual_vals[global_idx - 1] - pred_vals[global_idx - 1]
            decay = np.exp(-np.arange(HORIZON_STEPS) / 4.0)
            horizon_slice = horizon_slice + recent_err * decay

        horizon_slice = np.clip(horizon_slice, 0.0, None)
        if is_pv:
            # Enforce exact zero PV when baseline prediction is zero (nighttime)
            zero_mask = pred_vals[global_idx:end_idx] == 0.0
            horizon_slice[: len(zero_mask)][zero_mask] = 0.0

        rolling_mat[row_i] = horizon_slice

    return rolling_mat


def main():
    print("[1/4] Loading dataset and engineering features...")
    raw_df = pd.read_csv(DATA_FILE, index_col="timestamp", parse_dates=True)
    feat_df = build_features(raw_df)

    exclude_cols = {"target_load", "target_pv", "tariff_inr_kwh", "tod_period"}
    feature_cols = [c for c in feat_df.columns if c not in exclude_cols]

    months = feat_df.index.month
    test_month_nums = set(TEST_MONTHS.values())
    train_mask = (~months.isin(test_month_nums)) & (months != VAL_MONTH)
    val_mask = months == VAL_MONTH

    X_train = feat_df.loc[train_mask, feature_cols]
    y_train_load = feat_df.loc[train_mask, "target_load"]
    y_train_pv = feat_df.loc[train_mask, "target_pv"]

    X_val = feat_df.loc[val_mask, feature_cols]
    y_val_load = feat_df.loc[val_mask, "target_load"]
    val_peak_mask = feat_df.loc[val_mask, "is_peak"] == 1

    print(f"      Train rows: {len(X_train):,} | Val rows (Oct): {len(X_val):,}")

    # 2. Train Baseline MSE Load Model & PV Model
    print("[2/4] Training Baseline MSE LightGBM (Load) and PV LightGBM...")
    model_load_mse = train_lgbm(X_train, y_train_load, objective="regression")
    model_pv = train_lgbm(X_train, y_train_pv, objective="regression")

    # 3. Tune Peak Quantile q* on Validation Month (October)
    # Criterion: minimize peak-window under-prediction rate (<15%) while keeping overall RMSE low
    print("[3/4] Tuning peak-window quantile q* on Validation Month (October)...")
    val_mse_pred = model_load_mse.predict(X_val)
    best_q = 0.85
    best_score = float("inf")

    for q in QUANTILE_GRID:
        m_q = train_lgbm(X_train, y_train_load, objective="quantile", alpha=q)
        val_q_pred = np.where(val_peak_mask, m_q.predict(X_val), val_mse_pred)
        under_pen = np.maximum(0.0, y_val_load[val_peak_mask] - val_q_pred[val_peak_mask]).mean()
        over_pen = np.maximum(0.0, val_q_pred[val_peak_mask] - y_val_load[val_peak_mask]).mean()
        # Asymmetric validation score reflecting high demand-charge penalty for peak under-prediction
        asym_score = 4.0 * under_pen + 1.0 * over_pen
        print(f"      q = {q:.2f} -> Peak Under-Pred: {under_pen:.2f} kW | Over-Pred: {over_pen:.2f} kW | Score: {asym_score:.2f}")
        if asym_score < best_score:
            best_score = asym_score
            best_q = q

    print(f"      Selected optimal peak quantile q* = {best_q:.2f}")

    # Refit final models on Train + Validation (10 months) before evaluating held-out Test Months
    train_val_mask = ~months.isin(test_month_nums)
    X_tv = feat_df.loc[train_val_mask, feature_cols]
    y_tv_load = feat_df.loc[train_val_mask, "target_load"]
    y_tv_pv = feat_df.loc[train_val_mask, "target_pv"]

    final_load_mse = train_lgbm(X_tv, y_tv_load, objective="regression")
    final_load_quantile = train_lgbm(X_tv, y_tv_load, objective="quantile", alpha=best_q)
    final_pv_model = train_lgbm(X_tv, y_tv_pv, objective="regression")

    # Generate full-series predictions
    X_all = feat_df[feature_cols]
    pred_load_mse = pd.Series(final_load_mse.predict(X_all), index=feat_df.index).clip(lower=0.0)
    pred_load_q = pd.Series(final_load_quantile.predict(X_all), index=feat_df.index).clip(lower=0.0)
    pred_load_peak_aware = pd.Series(
        np.where(feat_df["is_peak"] == 1, pred_load_q, pred_load_mse),
        index=feat_df.index,
    )

    raw_pv_pred = final_pv_model.predict(X_all)
    # Zero out PV predictions at night when actual solar GHI is zero
    night_mask = raw_df.loc[feat_df.index, "ghi"] <= 1.0
    pred_pv = pd.Series(np.where(night_mask, 0.0, np.clip(raw_pv_pred, 0.0, None)), index=feat_df.index)

    # 4. Evaluate Statistical Metrics & Save Rolling Matrices for Both Test Months
    print("[4/4] Evaluating statistical metrics and generating rolling 24h forecast matrices...")
    metrics_rows = []

    for label, m_num in TEST_MONTHS.items():
        m_mask = feat_df.index.month == m_num
        sub = feat_df.loc[m_mask].copy()
        y_true = sub["target_load"]
        y_mse = pred_load_mse.loc[m_mask]
        y_pa = pred_load_peak_aware.loc[m_mask]
        pk = sub["is_peak"] == 1

        for model_name, y_hat in [("Baseline_MSE_LGBM", y_mse), (f"PeakAware_Quantile_LGBM_q{best_q:.2f}", y_pa)]:
            rmse_all = np.sqrt(mean_squared_error(y_true, y_hat))
            mae_all = mean_absolute_error(y_true, y_hat)
            rmse_pk = np.sqrt(mean_squared_error(y_true[pk], y_hat[pk]))
            under_rate_pk = (y_hat[pk] < y_true[pk]).mean() * 100.0
            mean_bias_pk = (y_hat[pk] - y_true[pk]).mean()

            metrics_rows.append({
                "test_month": label.upper(),
                "model": model_name,
                "overall_rmse_kw": round(rmse_all, 3),
                "overall_mae_kw": round(mae_all, 3),
                "peak_rmse_kw": round(rmse_pk, 3),
                "peak_underprediction_pct": round(under_rate_pk, 2),
                "peak_mean_bias_kw": round(mean_bias_pk, 3),
            })

        # Save aligned test-month table
        out_df = pd.DataFrame({
            "load_actual_kw": y_true,
            "load_pred_mse_kw": y_mse,
            "load_pred_peak_aware_kw": y_pa,
            "pv_actual_kw": sub["target_pv"],
            "pv_pred_kw": pred_pv.loc[m_mask],
            "is_peak": sub["is_peak"],
            "tod_period": sub["tod_period"],
            "tariff_inr_kwh": sub["tariff_inr_kwh"],
        })
        out_df.to_csv(RESULTS_DIR / f"test_predictions_{label}.csv")

        # Save rolling 24-hour (N x 96) forecast matrices for Step 3 LP Optimizer
        roll_mse = build_rolling_horizon_matrix(feat_df, pred_load_mse, feat_df["target_load"], m_num, is_pv=False)
        roll_pa = build_rolling_horizon_matrix(feat_df, pred_load_peak_aware, feat_df["target_load"], m_num, is_pv=False)
        roll_pv = build_rolling_horizon_matrix(feat_df, pred_pv, feat_df["target_pv"], m_num, is_pv=True)

        np.savez_compressed(
            RESULTS_DIR / f"rolling_forecasts_{label}.npz",
            load_mse=roll_mse,
            load_peak_aware=roll_pa,
            pv=roll_pv,
        )

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(RESULTS_DIR / "forecast_metrics.csv", index=False)
    print("\n=== FORECASTING EVALUATION SUMMARY ===")
    print(metrics_df.to_string(index=False))
    print("\nSUCCESS: Saved forecast metrics and rolling 24h forecast matrices to 'results/'.")


if __name__ == "__main__":
    main()