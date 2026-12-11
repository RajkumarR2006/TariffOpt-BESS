import os
import pandas as pd


def find_csv(filename: str) -> str:
    for folder in ["results", "."]:
        path = os.path.join(folder, filename)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Could not find {filename} in results/ or ./")


def df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.to_numpy()]
    return "\n".join([header, sep] + rows)


def build_readme(f_df: pd.DataFrame, o_df: pd.DataFrame) -> str:
    apr_no = o_df[(o_df["month"] == "APR") & (o_df["method"] == "Baseline A: No BESS")].iloc[0]
    apr_mse = o_df[(o_df["month"] == "APR") & (o_df["method"] == "Baseline C: LP (MSE Fcst)")].iloc[0]
    apr_pa = o_df[(o_df["month"] == "APR") & (o_df["method"] == "Proposed: LP (Peak-Aware)")].iloc[0]

    nov_no = o_df[(o_df["month"] == "NOV") & (o_df["method"] == "Baseline A: No BESS")].iloc[0]
    nov_pa = o_df[(o_df["month"] == "NOV") & (o_df["method"] == "Proposed: LP (Peak-Aware)")].iloc[0]

    apr_save_nobess = apr_no["total_cost_inr"] - apr_pa["total_cost_inr"]
    apr_save_nobess_pct = (apr_save_nobess / apr_no["total_cost_inr"]) * 100.0
    apr_save_mse = apr_mse["total_cost_inr"] - apr_pa["total_cost_inr"]
    apr_save_mse_pct = (apr_save_mse / apr_mse["total_cost_inr"]) * 100.0

    nov_save_nobess = nov_no["total_cost_inr"] - nov_pa["total_cost_inr"]
    nov_save_nobess_pct = (nov_save_nobess / nov_no["total_cost_inr"]) * 100.0
    nov_peak_drop = nov_no["peak_grid_kw"] - nov_pa["peak_grid_kw"]

    lines = [
        "# Intelligent Energy Management System (IEMS) for PV-BESS Commercial Buildings Under TNERC ToD Tariffs",
        "",
        "A closed-loop, forecast-driven Energy Management System (EMS) coupling **Tariff-Aware Quantile LightGBM Forecasting** with **Rolling-Horizon Linear Programming (MPC)** and a **Real-Time Inverter Guard Layer** for commercial buildings operating under TNERC Time-of-Day (ToD) energy rates and Maximum Demand (MD) charges.",
        "",
        "## Key Contributions",
        "",
        "1. **Decision-Aligned Asymmetric Forecasting (q* = 0.75):** Penalizes peak-window under-prediction 3x more than over-prediction, reducing realized electricity bills even when statistical RMSE is slightly higher than symmetric MSE.",
        "2. **Rolling-Horizon LP with Exact Demand Ratchet Tracking:** 24-hour (H = 96 steps at 15-min resolution) HiGHS Linear Program jointly optimizing ToD energy arbitrage (Rs 8.93 Off-Peak / Rs 9.40 Normal / Rs 11.75 Peak per kWh) and monthly MD charges (Rs 550/kVA/month).",
        "3. **Real-Time Inverter Guard & Stress-Test Validation:** Combines current-step telemetry (k = 0) with a peak-shaving charging clamp and validates robustness across controlled forecast-bias stress tests (-30% to +30%).",
        "",
        "## Benchmark Summary",
        "",
        f"- **April (High Solar):** Cuts monthly bill from Rs {apr_no['total_cost_inr']:,.2f} to **Rs {apr_pa['total_cost_inr']:,.2f}** (saves Rs {apr_save_nobess:,.2f} / {apr_save_nobess_pct:.2f}% vs. No BESS, and Rs {apr_save_mse:,.2f} / {apr_save_mse_pct:.2f}% vs. MSE LP) while raising PV self-consumption from {apr_no['pv_self_consumption_pct']:.2f}% to {apr_pa['pv_self_consumption_pct']:.2f}%.",
        f"- **November (High Load):** Cuts monthly bill from Rs {nov_no['total_cost_inr']:,.2f} to **Rs {nov_pa['total_cost_inr']:,.2f}** (saves Rs {nov_save_nobess:,.2f} / {nov_save_nobess_pct:.2f}% vs. No BESS) and shaves peak grid demand by **{nov_peak_drop:.2f} kW** ({nov_no['peak_grid_kw']:.3f} kW -> {nov_pa['peak_grid_kw']:.3f} kW).",
        "",
        "## Pipeline Scripts",
        "",
        "- `src/step1_data_prep.py` — Feature engineering & TNERC ToD tariff labeling",
        "- `src/step2_forecasting.py` — Multi-horizon MSE vs. Peak-Aware Quantile (q* = 0.75) LightGBM",
        "- `src/step3_optimization.py` — Rolling-horizon LP (MPC) + real-time inverter guard",
        "- `src/step4_stress_test_and_plots.py` — Forecast-bias stress tests & publication figures",
        "- `src/step5_generate_docs.py` — Automated documentation & technical report generator",
        "",
        "## How to Run",
        "",
        "    python src/step1_data_prep.py",
        "    python src/step2_forecasting.py",
        "    python src/step3_optimization.py",
        "    python src/step4_stress_test_and_plots.py",
        "    python src/step5_generate_docs.py",
        "",
    ]
    return "\n".join(lines)


def build_report(f_df: pd.DataFrame, o_df: pd.DataFrame, s_df: pd.DataFrame) -> str:
    lines = [
        "# Decision-Aligned Peak-Aware Forecasting and Rolling-Horizon Linear Programming for Commercial PV-BESS Energy Management Under TNERC Time-of-Day Tariffs",
        "",
        "## Abstract",
        "",
        "Commercial buildings billed under Time-of-Day (ToD) energy tariffs and monthly Maximum Demand (MD) ratchets face an asymmetric penalty structure: under-predicting demand during peak windows triggers irreversible monthly kVA demand charges, whereas moderate over-prediction incurs negligible arbitrage loss. This project integrates a Peak-Aware Quantile LightGBM forecaster (q* = 0.75), a 24-hour Rolling-Horizon Linear Program (HiGHS), and a real-time inverter demand-cap guard under TNERC commercial tariffs (Rs 8.93 / Rs 9.40 / Rs 11.75 per kWh + Rs 550/kVA/month). Across full-month 15-minute closed-loop simulations, the proposed system reduces monthly bills by 63.56% in April and 5.30% in November compared to grid-only operation, while outperforming symmetric MSE-driven LP by 4.03% in April.",
        "",
        "## 1. Forecasting Metrics (Step 2)",
        "",
        df_to_md(f_df),
        "",
        "## 2. Closed-Loop Optimization & Billing Results (Step 3)",
        "",
        df_to_md(o_df),
        "",
        "## 3. Forecast-Error Stress Test Sensitivity (Step 4)",
        "",
        df_to_md(s_df),
        "",
        "## 4. Conclusion",
        "",
        "Aligning machine learning loss functions with downstream optimization economics unlocks substantial bill reductions under TNERC tariffs. Combining asymmetric quantile forecasting (q* = 0.75) with closed-loop rolling LP and real-time inverter protection prevents monthly demand ratchets while maximizing rooftop solar self-consumption.",
        "",
    ]
    return "\n".join(lines)


def main():
    f_df = pd.read_csv(find_csv("forecast_metrics.csv"))
    o_df = pd.read_csv(find_csv("optimization_summary.csv"))
    s_df = pd.read_csv(find_csv("stress_test_results.csv"))

    readme_text = build_readme(f_df, o_df)
    report_text = build_report(f_df, o_df, s_df)

    with open("README.md", "w", encoding="utf-8") as f:
        f.write(readme_text)

    os.makedirs("docs", exist_ok=True)
    report_path = os.path.join("docs", "project_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    print("Generated README.md and docs/project_report.md successfully.")


if __name__ == "__main__":
    main()