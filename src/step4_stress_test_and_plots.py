import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from step3_optimization import (
    CONFIG,
    simulate_baseline_no_bess,
    simulate_baseline_rule_based,
    simulate_rolling_lp,
    compute_monthly_bill,
)


def find_file(filename: str) -> str:
    """Checks results/, data/processed/, and the main folder for the file."""
    for folder in ["results", os.path.join("data", "processed"), "."]:
        full_path = os.path.join(folder, filename)
        if os.path.exists(full_path):
            return full_path
    raise FileNotFoundError(f"Cannot find {filename} in results/, data/processed/, or ./")


# ==============================================================================
# 1. CONTROLLED FORECAST-ERROR STRESS TESTS (CONTRIBUTION 3)
# ==============================================================================
def run_stress_tests():
    """
    Tests robustness of the Rolling-Horizon LP under controlled forecast bias scenarios:
      - Unbiased Oracle (0% error)
      - Peak-Window Load Under-Prediction (-15%, -30%) -> tests early battery depletion & MD spikes
      - Peak-Window Load Over-Prediction (+15%, +30%) -> mimics conservative peak-aware buffer
      - Daytime PV Over-Prediction (+25% PV error) -> tests cloud-drop vulnerability
    """
    months = [
        ("APR", find_file("test_predictions_apr.csv")),
        ("NOV", find_file("test_predictions_nov.csv")),
    ]

    scenarios = [
        ("0. Oracle (0% Error)", 0.0, 0.0),
        ("1. Peak Load Under-Fcst (-15%)", -0.15, 0.0),
        ("2. Peak Load Under-Fcst (-30%)", -0.30, 0.0),
        ("3. Peak Load Over-Fcst (+15%)", +0.15, 0.0),
        ("4. Peak Load Over-Fcst (+30%)", +0.30, 0.0),
        ("5. PV Over-Fcst (+25%)", 0.0, +0.25),
    ]

    stress_rows = []
    H = CONFIG["horizon_steps"]

    for month_name, csv_path in months:
        print(f"\n==================== {month_name} STRESS TESTS ====================")
        df = pd.read_csv(csv_path)
        N = len(df)
        la = df["load_actual_kw"].to_numpy()
        pa = df["pv_actual_kw"].to_numpy()
        is_pk = df["is_peak"].to_numpy()

        # Build base perfect-foresight rolling matrices (N, H)
        load_base = np.zeros((N, H))
        pv_base = np.zeros((N, H))
        pk_base = np.zeros((N, H))
        for t in range(N):
            idx_h = np.minimum(np.arange(t, t + H), N - 1)
            load_base[t] = la[idx_h]
            pv_base[t] = pa[idx_h]
            pk_base[t] = is_pk[idx_h]

        for scen_name, peak_load_bias, pv_bias in scenarios:
            load_pert = load_base.copy()
            pv_pert = pv_base.copy()

            # Apply bias to future forecast steps (k = 1..H-1) during peak windows
            load_pert[:, 1:] = np.where(
                pk_base[:, 1:] == 1,
                load_base[:, 1:] * (1.0 + peak_load_bias),
                load_base[:, 1:],
            )
            pv_pert[:, 1:] = np.maximum(0.0, pv_base[:, 1:] * (1.0 + pv_bias))

            sim_df = simulate_rolling_lp(
                df, load_pert, pv_pert, CONFIG, label=f"{month_name}-{scen_name}"
            )
            kpi = compute_monthly_bill(sim_df, CONFIG)
            stress_rows.append({
                "month": month_name,
                "scenario": scen_name,
                "peak_load_bias_pct": int(peak_load_bias * 100),
                "pv_bias_pct": int(pv_bias * 100),
                **kpi,
            })

    stress_df = pd.DataFrame(stress_rows)
    out_csv = "results/stress_test_results.csv" if os.path.isdir("results") else "stress_test_results.csv"
    stress_df.to_csv(out_csv, index=False)
    print("\n==================== STRESS TEST SUMMARY ====================")
    print(stress_df.to_string(index=False))
    return stress_df


# ==============================================================================
# 2. PUBLICATION-GRADE FIGURES FOR REPORT & SLIDES
# ==============================================================================
def generate_all_figures(stress_df: pd.DataFrame):
    fig_dir = "results/figures" if os.path.isdir("results") else "figures"
    os.makedirs(fig_dir, exist_ok=True)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 180,
    })

    # Re-run trajectories for plotting detailed 48-hour dispatch & SOC profiles
    trajs = {}
    for month_name, c_name, n_name in [
        ("APR", "test_predictions_apr.csv", "rolling_forecasts_apr.npz"),
        ("NOV", "test_predictions_nov.csv", "rolling_forecasts_nov.npz"),
    ]:
        df = pd.read_csv(find_file(c_name))
        npz = np.load(find_file(n_name))
        trajs[month_name] = {
            "No BESS": simulate_baseline_no_bess(df, CONFIG),
            "Rule-Based": simulate_baseline_rule_based(df, CONFIG),
            "LP (MSE)": simulate_rolling_lp(df, npz["load_mse"], npz["pv"], CONFIG, f"{month_name}-Plot-MSE"),
            "LP (Peak-Aware)": simulate_rolling_lp(df, npz["load_peak_aware"], npz["pv"], CONFIG, f"{month_name}-Plot-PA"),
        }

    summary_path = "results/optimization_summary.csv" if os.path.exists("results/optimization_summary.csv") else "optimization_summary.csv"
    summary_df = pd.read_csv(summary_path)

    # --------------------------------------------------------------------------
    # FIGURE 1: Monthly Cost Breakdown (Energy + Demand Charge) Across Methods
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    short_labels = ["No BESS", "Rule-Based", "LP (MSE)", "LP (Peak-Aware)", "Oracle LP"]

    for ax, month_name, title in zip(
        axes,
        ["APR", "NOV"],
        ["April 2023 (High Solar / Moderate Load)", "November 2023 (High Load / Lower Solar)"],
    ):
        sub = summary_df[summary_df["month"] == month_name].reset_index(drop=True)
        x = np.arange(len(sub))
        e_cost = sub["energy_cost_inr"].to_numpy() / 1000.0
        d_cost = sub["demand_cost_inr"].to_numpy() / 1000.0
        tot = e_cost + d_cost

        ax.bar(x, e_cost, width=0.55, label="ToD Energy Charge (₹k)", color="#2b5c8f")
        ax.bar(x, d_cost, width=0.55, bottom=e_cost, label="Max Demand Charge (₹k)", color="#e07a5f")

        for i, total_val in enumerate(tot):
            ax.text(i, total_val + max(tot) * 0.015, f"₹{total_val:.1f}k", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, rotation=18, ha="right")
        ax.set_ylabel("Monthly Electricity Bill (₹ Thousands)")
        ax.set_title(title)
        ax.set_ylim(0, max(tot) * 1.14)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="upper right")

    fig.suptitle("TNERC Commercial Monthly Electricity Bill Comparison Across Dispatch Strategies", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig1_path = os.path.join(fig_dir, "fig1_monthly_bill_breakdown.png")
    plt.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # FIGURE 2: 48-Hour Dispatch & SOC Trajectory (November Peak-Shaving Showcase)
    # --------------------------------------------------------------------------
    start_idx, end_idx = 12 * 96, 14 * 96
    df_pa = trajs["NOV"]["LP (Peak-Aware)"].iloc[start_idx:end_idx].reset_index(drop=True)
    df_no = trajs["NOV"]["No BESS"].iloc[start_idx:end_idx].reset_index(drop=True)
    df_rb = trajs["NOV"]["Rule-Based"].iloc[start_idx:end_idx].reset_index(drop=True)
    t_hrs = np.arange(len(df_pa)) * 0.25

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 8.2), sharex=True)

    # Shade TNERC Peak Windows (6-10 AM, 6-10 PM)
    for ax in (ax1, ax2, ax3):
        for i in range(len(df_pa)):
            if df_pa.loc[i, "is_peak"] == 1:
                ax.axvspan(t_hrs[i], t_hrs[i] + 0.25, color="#ffd6cc", alpha=0.35, lw=0)

    # Panel 1: Building Load & Solar PV
    ax1.plot(t_hrs, df_pa["load_actual_kw"], label="Commercial Building Load (kW)", color="#1d3557", lw=1.8)
    ax1.plot(t_hrs, df_pa["pv_actual_kw"], label="Coimbatore Rooftop PV (kW)", color="#f4a261", lw=1.8)
    ax1.set_ylabel("Power (kW)")
    ax1.set_title("48-Hour Closed-Loop Operation (Nov 13–14) — Shaded Bands = TNERC Peak Windows (₹11.75/kWh)")
    ax1.legend(loc="upper right")
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Panel 2: Grid Import Comparison (No BESS vs Rule-Based vs Proposed LP)
    ax2.plot(t_hrs, df_no["p_grid_kw"], label="Baseline A: No BESS Grid Import", color="#8d99ae", linestyle="--", lw=1.5)
    ax2.plot(t_hrs, df_rb["p_grid_kw"], label="Baseline B: Rule-Based Grid Import", color="#2a9d8f", lw=1.5)
    ax2.plot(t_hrs, df_pa["p_grid_kw"], label="Proposed: LP (Peak-Aware) Grid Import", color="#d62828", lw=2.0)
    ax2.axhline(78.281, color="#d62828", linestyle=":", lw=1.2, label="LP Monthly MD Ratchet (78.28 kW)")
    ax2.set_ylabel("Grid Import (kW)")
    ax2.legend(loc="upper right", ncol=2)
    ax2.grid(True, linestyle="--", alpha=0.4)

    # Panel 3: Battery State of Charge (SOC %)
    ax3.plot(t_hrs, df_pa["soc"] * 100.0, label="LP (Peak-Aware) SOC (%)", color="#2b5c8f", lw=2.0)
    ax3.plot(t_hrs, df_rb["soc"] * 100.0, label="Rule-Based SOC (%)", color="#2a9d8f", linestyle="--", lw=1.5)
    ax3.axhline(CONFIG["soc_min"] * 100.0, color="gray", linestyle=":", lw=1.0)
    ax3.axhline(CONFIG["soc_max"] * 100.0, color="gray", linestyle=":", lw=1.0)
    ax3.set_ylabel("Battery SOC (%)")
    ax3.set_xlabel("Time Elapsed Over 48 Hours (Hours)")
    ax3.set_ylim(10, 100)
    ax3.legend(loc="upper right")
    ax3.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig2_path = os.path.join(fig_dir, "fig2_nov_48h_dispatch_soc.png")
    plt.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # FIGURE 3: Forecast-Error Stress Test Sensitivity (Asymmetric Peak Bias)
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    scen_short = ["Oracle (0%)", "Peak -15%", "Peak -30%", "Peak +15%", "Peak +30%", "PV +25%"]

    for ax, month_name, title in zip(
        axes,
        ["APR", "NOV"],
        ["April Stress Test: Bill & Peak Sensitivity", "November Stress Test: Bill & Peak Sensitivity"],
    ):
        sub = stress_df[stress_df["month"] == month_name].reset_index(drop=True)
        x = np.arange(len(sub))
        bills = sub["total_cost_inr"].to_numpy() / 1000.0
        peaks = sub["peak_grid_kw"].to_numpy()

        colors = ["#2a9d8f", "#e76f51", "#d62828", "#457b9d", "#1d3557", "#f4a261"]
        ax.bar(x, bills, width=0.52, color=colors)
        ax.set_xticks(x)
        ax.set_xticklabels(scen_short)
        ax.set_ylabel("Realized Monthly Bill (₹ Thousands)")
        ax.set_title(title)
        ax.set_ylim(min(bills) * 0.90, max(bills) * 1.08)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        for i, (b_val, pk_val) in enumerate(zip(bills, peaks)):
            ax.text(i, b_val + (max(bills) - min(bills)) * 0.03, f"₹{b_val:.2f}k\n({pk_val:.1f}kW)", ha="center", va="bottom", fontsize=7.8)

    fig.suptitle("Contribution 3: Asymmetric Impact of Peak Under-Prediction vs. Over-Prediction", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig3_path = os.path.join(fig_dir, "fig3_forecast_error_stress_test.png")
    plt.savefig(fig3_path, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved figures to {fig_dir}/:")
    print(f"  - {fig1_path}")
    print(f"  - {fig2_path}")
    print(f"  - {fig3_path}")


if __name__ == "__main__":
    stress_df = run_stress_tests()
    generate_all_figures(stress_df)
