import os
import time
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

# ==============================================================================
# 1. SYSTEM & TNERC COMMERCIAL TARIFF CONFIGURATION
# ==============================================================================
CONFIG = {
    # Time step & Horizon
    "dt_hours": 0.25,            # 15-minute resolution
    "horizon_steps": 96,         # 24-hour rolling lookahead (96 * 15 min)

    # TNERC Commercial Tariff (aligned with Step 1 energy rates: 8.93 / 9.40 / 11.75)
    # Peak surcharge = +25% over Normal (9.40 * 1.25 = 11.75 INR/kWh)
    # Off-Peak rebate = -5% under Normal (9.40 * 0.95 = 8.93 INR/kWh)
    "demand_charge_inr_kva": 550.0,  # TNERC HT/LT Commercial MD charge (INR/kVA/month)
    "power_factor": 0.95,            # Assumed building power factor (kVA = kW / PF)
    "allow_grid_export": False,      # Zero-export rule (surplus PV curtailed if BESS full)

    # BESS Hardware Specifications (sized for ~100 kVA commercial feeder)
    "bess_capacity_kwh": 200.0,      # Total nominal energy capacity (kWh)
    "bess_max_power_kw": 50.0,       # Max charge/discharge inverter rating (kW)
    "soc_min": 0.15,                 # 15% minimum SOC reserve (30 kWh)
    "soc_max": 0.95,                 # 95% maximum SOC ceiling (190 kWh)
    "soc_init": 0.50,                # 50% initial SOC at month start (100 kWh)
    "eta_ch": 0.95,                  # Charging efficiency (round-trip = 0.9025)
    "eta_dis": 0.95,                 # Discharging efficiency
    "cycle_wear_cost_inr_kwh": 0.15, # Small degradation tie-breaker to prevent zero-gain cycling
}


def get_effective_demand_rate(cfg: dict) -> float:
    """Convert INR/kVA/month demand charge to INR/kW/month via power factor."""
    return cfg["demand_charge_inr_kva"] / cfg["power_factor"]


# ==============================================================================
# 2. REAL-TIME PLANT PHYSICS & INVERTER GUARD LAYER
# ==============================================================================
def step_plant_physics(
    soc_prev: float,
    p_ch_cmd: float,
    p_dis_cmd: float,
    load_actual: float,
    pv_actual: float,
    cfg: dict,
    p_grid_cap_kw: float = None,
):
    """
    Executes one 15-minute physical time step with real-time inverter protection:
    - Enforces BESS power limits and SOC bounds [soc_min, soc_max].
    - Enforces peak-shaving grid import ceiling (p_grid_cap_kw) so grid-charging
      never creates an avoidable new monthly maximum demand spike.
    - Enforces non-negative grid import (zero grid export -> excess PV curtailed).
    - Guarantees exact physical power balance: P_grid + PV_used + P_dis = Load + P_ch.
    """
    dt = cfg["dt_hours"]
    cap = cfg["bess_capacity_kwh"]
    p_max = cfg["bess_max_power_kw"]
    eta_c = cfg["eta_ch"]
    eta_d = cfg["eta_dis"]

    # 1. Clamp charging power to physical power & available SOC headroom
    max_ch_energy = max(0.0, (cfg["soc_max"] - soc_prev) * cap / (eta_c * dt))
    p_ch = float(np.clip(p_ch_cmd, 0.0, min(p_max, max_ch_energy)))

    # 2. Real-time demand-cap guard on grid charging
    if p_grid_cap_kw is not None and p_ch > 0.0:
        max_ch_under_cap = max(0.0, p_grid_cap_kw - (load_actual - pv_actual))
        p_ch = min(p_ch, max_ch_under_cap)

    # 3. Clamp discharging power to physical power & available stored energy
    max_dis_energy = max(0.0, (soc_prev - cfg["soc_min"]) * cap * eta_d / dt)
    p_dis = float(np.clip(p_dis_cmd, 0.0, min(p_max, max_dis_energy)))

    # 4. Prevent exporting battery discharge back to the grid
    max_needed_dis = max(0.0, load_actual - pv_actual + p_ch)
    if p_dis > max_needed_dis:
        p_dis = max_needed_dis

    # 5. Update realized SOC
    soc_next = soc_prev + (eta_c * p_ch - p_dis / eta_d) * dt / cap
    soc_next = float(np.clip(soc_next, cfg["soc_min"], cfg["soc_max"]))

    # 6. Power balance & PV curtailment
    net_demand = load_actual - pv_actual + p_ch - p_dis
    if net_demand >= 0.0:
        p_grid = net_demand
        pv_curtailed = 0.0
    else:
        p_grid = 0.0
        pv_curtailed = -net_demand

    return {
        "soc_next": soc_next,
        "p_ch": p_ch,
        "p_dis": p_dis,
        "p_grid": p_grid,
        "pv_curtailed": pv_curtailed,
    }


def compute_monthly_bill(sim_df: pd.DataFrame, cfg: dict) -> dict:
    """Computes full TNERC monthly bill (ToD Energy + Maximum Demand Charge) and operational KPIs."""
    dt = cfg["dt_hours"]
    eff_md_rate = get_effective_demand_rate(cfg)

    energy_cost = float((sim_df["p_grid_kw"] * dt * sim_df["tariff_inr_kwh"]).sum())
    peak_grid_kw = float(sim_df["p_grid_kw"].max())
    peak_grid_kva = peak_grid_kw / cfg["power_factor"]
    demand_cost = float(peak_grid_kw * eff_md_rate)
    total_cost = energy_cost + demand_cost

    total_pv_kwh = float((sim_df["pv_actual_kw"] * dt).sum())
    total_curtailed_kwh = float((sim_df["pv_curtailed_kw"] * dt).sum())
    total_grid_kwh = float((sim_df["p_grid_kw"] * dt).sum())

    pv_self_consumption_pct = (
        100.0 * (total_pv_kwh - total_curtailed_kwh) / total_pv_kwh
        if total_pv_kwh > 0
        else 100.0
    )

    total_throughput_kwh = float(((sim_df["p_ch_kw"] + sim_df["p_dis_kw"]) * dt).sum())
    usable_cap_kwh = cfg["bess_capacity_kwh"] * (cfg["soc_max"] - cfg["soc_min"])
    eq_full_cycles = (total_throughput_kwh / 2.0) / usable_cap_kwh

    peak_window_grid_kwh = float(
        (sim_df.loc[sim_df["is_peak"] == 1, "p_grid_kw"] * dt).sum()
    )

    return {
        "total_cost_inr": round(total_cost, 2),
        "energy_cost_inr": round(energy_cost, 2),
        "demand_cost_inr": round(demand_cost, 2),
        "peak_grid_kw": round(peak_grid_kw, 3),
        "peak_grid_kva": round(peak_grid_kva, 3),
        "total_grid_kwh": round(total_grid_kwh, 2),
        "peak_window_grid_kwh": round(peak_window_grid_kwh, 2),
        "pv_curtailed_kwh": round(total_curtailed_kwh, 2),
        "pv_self_consumption_pct": round(pv_self_consumption_pct, 2),
        "eq_full_cycles": round(eq_full_cycles, 2),
    }


# ==============================================================================
# 3. BASELINE A (NO BATTERY) & BASELINE B (RULE-BASED DISPATCH)
# ==============================================================================
def simulate_baseline_no_bess(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Baseline A: Grid-only operation without battery storage."""
    records = []
    for row in df.itertuples():
        res = step_plant_physics(
            soc_prev=cfg["soc_init"],
            p_ch_cmd=0.0,
            p_dis_cmd=0.0,
            load_actual=row.load_actual_kw,
            pv_actual=row.pv_actual_kw,
            cfg=cfg,
        )
        records.append({
            "timestamp": row.timestamp,
            "load_actual_kw": row.load_actual_kw,
            "pv_actual_kw": row.pv_actual_kw,
            "tod_period": row.tod_period,
            "is_peak": row.is_peak,
            "tariff_inr_kwh": row.tariff_inr_kwh,
            "soc": cfg["soc_init"],
            "p_ch_kw": res["p_ch"],
            "p_dis_kw": res["p_dis"],
            "p_grid_kw": res["p_grid"],
            "pv_curtailed_kw": res["pv_curtailed"],
        })
    return pd.DataFrame(records)


def simulate_baseline_rule_based(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Baseline B: Demand-Safe Tariff Rule-Based Heuristic:
    - OFF_PEAK (22:00–06:00): Charge BESS from surplus PV or off-peak grid up to 85% SOC,
      capped by p_max_so_far so charging never sets a new MD spike.
    - NORMAL (10:00–18:00): Charge BESS only from surplus PV (PV > Load).
    - PEAK (06:00–10:00 & 18:00–22:00): Discharge BESS to cover net load (Load - PV).
    """
    soc = cfg["soc_init"]
    p_max = cfg["bess_max_power_kw"]
    p_max_so_far = max(0.0, float(df["load_actual_kw"].iloc[0] - df["pv_actual_kw"].iloc[0]))
    records = []

    for row in df.itertuples():
        net_load = row.load_actual_kw - row.pv_actual_kw
        p_ch_cmd = 0.0
        p_dis_cmd = 0.0

        if row.tod_period == "PEAK":
            if net_load > 0:
                p_dis_cmd = min(p_max, net_load)
            else:
                p_ch_cmd = min(p_max, -net_load)
        elif row.tod_period == "OFF_PEAK":
            if net_load < 0:
                p_ch_cmd = min(p_max, -net_load)
            elif soc < 0.85:
                p_ch_cmd = p_max * 0.60
        else:  # NORMAL daytime window
            if net_load < 0:
                p_ch_cmd = min(p_max, -net_load)

        res = step_plant_physics(
            soc_prev=soc,
            p_ch_cmd=p_ch_cmd,
            p_dis_cmd=p_dis_cmd,
            load_actual=row.load_actual_kw,
            pv_actual=row.pv_actual_kw,
            cfg=cfg,
            p_grid_cap_kw=p_max_so_far,
        )
        p_max_so_far = max(p_max_so_far, res["p_grid"])
        records.append({
            "timestamp": row.timestamp,
            "load_actual_kw": row.load_actual_kw,
            "pv_actual_kw": row.pv_actual_kw,
            "tod_period": row.tod_period,
            "is_peak": row.is_peak,
            "tariff_inr_kwh": row.tariff_inr_kwh,
            "soc": res["soc_next"],
            "p_ch_kw": res["p_ch"],
            "p_dis_kw": res["p_dis"],
            "p_grid_kw": res["p_grid"],
            "pv_curtailed_kw": res["pv_curtailed"],
        })
        soc = res["soc_next"]

    return pd.DataFrame(records)


# ==============================================================================
# 4. ROLLING-HORIZON LINEAR PROGRAM (MPC WITH DEMAND RATCHET TRACKING)
# ==============================================================================
class RollingHorizonLPController:
    """
    Solves a 24-hour (H=96) Linear Program at every 15-minute step using HiGHS:
    - Step k=0 uses realized current interval net demand (nowcast/telemetry).
    - Steps k=1..H-1 use 24-hour rolling LightGBM forecasts.
    Decision variables (4*H + 1):
      - P_grid[0..H-1] >= 0
      - P_ch[0..H-1]   in [0, P_max]
      - P_dis[0..H-1]  in [0, P_max]
      - SOC[0..H-1]    in [SOC_min, SOC_max]
      - P_new_max      >= P_max_so_far
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.H = cfg["horizon_steps"]
        self.dt = cfg["dt_hours"]
        self.cap = cfg["bess_capacity_kwh"]
        self.p_max = cfg["bess_max_power_kw"]
        self.eta_c = cfg["eta_ch"]
        self.eta_d = cfg["eta_dis"]
        self.eff_md_rate = get_effective_demand_rate(cfg)
        self._build_static_lp_matrices()

    def _build_static_lp_matrices(self):
        H = self.H
        n_vars = 4 * H + 1
        self.n_vars = n_vars

        self.idx_grid = slice(0, H)
        self.idx_ch = slice(H, 2 * H)
        self.idx_dis = slice(2 * H, 3 * H)
        self.idx_soc = slice(3 * H, 4 * H)
        self.idx_pmax = 4 * H

        self.lb = np.zeros(n_vars)
        self.ub = np.full(n_vars, np.inf)

        self.ub[self.idx_ch] = self.p_max
        self.ub[self.idx_dis] = self.p_max
        self.lb[self.idx_soc] = self.cfg["soc_min"]
        self.ub[self.idx_soc] = self.cfg["soc_max"]

        n_cons = 3 * H
        A = lil_matrix((n_cons, n_vars), dtype=float)

        c_ch = self.eta_c * self.dt / self.cap
        c_dis = self.dt / (self.eta_d * self.cap)

        for k in range(H):
            A[k, 3 * H + k] = 1.0
            if k > 0:
                A[k, 3 * H + k - 1] = -1.0
            A[k, H + k] = -c_ch
            A[k, 2 * H + k] = c_dis

            row_pb = H + k
            A[row_pb, k] = 1.0
            A[row_pb, H + k] = -1.0
            A[row_pb, 2 * H + k] = 1.0

            row_md = 2 * H + k
            A[row_md, k] = 1.0
            A[row_md, self.idx_pmax] = -1.0

        self.A_csc = A.tocsc()
        self.con_lb = np.full(n_cons, -np.inf)
        self.con_ub = np.full(n_cons, np.inf)
        self.con_ub[2 * H : 3 * H] = 0.0

    def solve_step(
        self,
        soc_curr: float,
        p_max_so_far: float,
        load_fcst: np.ndarray,
        pv_fcst: np.ndarray,
        tariff_vec: np.ndarray,
    ):
        H = self.H
        lb = self.lb.copy()
        lb[self.idx_pmax] = p_max_so_far

        con_lb = self.con_lb.copy()
        con_ub = self.con_ub.copy()

        con_lb[0] = soc_curr
        con_ub[0] = soc_curr
        con_lb[1:H] = 0.0
        con_ub[1:H] = 0.0

        net_fcst = load_fcst - pv_fcst
        con_lb[H : 2 * H] = net_fcst

        c = np.zeros(self.n_vars)
        c[self.idx_grid] = tariff_vec * self.dt
        wear = self.cfg["cycle_wear_cost_inr_kwh"] * self.dt
        c[self.idx_ch] = wear
        c[self.idx_dis] = wear
        c[3 * H + (H - 1)] = -8.93 * self.cap * 0.90
        c[self.idx_pmax] = self.eff_md_rate

        res = milp(
            c=c,
            integrality=np.zeros(self.n_vars),
            bounds=Bounds(lb, self.ub),
            constraints=LinearConstraint(self.A_csc, con_lb, con_ub),
        )

        if res.success and res.x is not None:
            p_ch_0 = float(res.x[H])
            p_dis_0 = float(res.x[2 * H])
            p_new_max_opt = float(res.x[self.idx_pmax])
            return p_ch_0, p_dis_0, p_new_max_opt
        else:
            return 0.0, 0.0, p_max_so_far


def simulate_rolling_lp(
    df: pd.DataFrame,
    load_rolling_mat: np.ndarray,
    pv_rolling_mat: np.ndarray,
    cfg: dict,
    label: str = "LP",
) -> pd.DataFrame:
    """Runs full-month closed-loop MPC simulation using realized k=0 + 24h rolling forecasts."""
    t0 = time.time()
    controller = RollingHorizonLPController(cfg)
    N = len(df)
    H = cfg["horizon_steps"]

    tariffs = df["tariff_inr_kwh"].to_numpy()
    load_actuals = df["load_actual_kw"].to_numpy()
    pv_actuals = df["pv_actual_kw"].to_numpy()
    timestamps = df["timestamp"].to_numpy()
    tod_periods = df["tod_period"].to_numpy()
    is_peaks = df["is_peak"].to_numpy()

    soc = cfg["soc_init"]
    p_max_so_far = 0.0
    records = []

    for t in range(N):
        idx_h = np.arange(t, t + H) % 96
        tariff_h = tariffs[idx_h]

        # Step k=0 uses realized current step telemetry; k=1..H-1 uses rolling forecast
        load_h = load_rolling_mat[t].copy()
        pv_h = pv_rolling_mat[t].copy()
        load_h[0] = load_actuals[t]
        pv_h[0] = pv_actuals[t]

        p_ch_cmd, p_dis_cmd, p_new_max_opt = controller.solve_step(
            soc_curr=soc,
            p_max_so_far=p_max_so_far,
            load_fcst=load_h,
            pv_fcst=pv_h,
            tariff_vec=tariff_h,
        )

        # Apply first step with real-time inverter protection capped at optimizer's planned ratchet
        phys = step_plant_physics(
            soc_prev=soc,
            p_ch_cmd=p_ch_cmd,
            p_dis_cmd=p_dis_cmd,
            load_actual=load_actuals[t],
            pv_actual=pv_actuals[t],
            cfg=cfg,
            p_grid_cap_kw=p_new_max_opt,
        )

        p_max_so_far = max(p_max_so_far, phys["p_grid"])
        records.append({
            "timestamp": timestamps[t],
            "load_actual_kw": load_actuals[t],
            "pv_actual_kw": pv_actuals[t],
            "tod_period": tod_periods[t],
            "is_peak": is_peaks[t],
            "tariff_inr_kwh": tariffs[t],
            "soc": phys["soc_next"],
            "p_ch_kw": phys["p_ch"],
            "p_dis_kw": phys["p_dis"],
            "p_grid_kw": phys["p_grid"],
            "pv_curtailed_kw": phys["pv_curtailed"],
        })
        soc = phys["soc_next"]

    elapsed = time.time() - t0
    print(f"[{label}] Solved {N} rolling LP horizons in {elapsed:.2f}s (Peak Grid = {p_max_so_far:.3f} kW)")
    return pd.DataFrame(records)


# ==============================================================================
# 5. MAIN BENCHMARK EXECUTION (APRIL & NOVEMBER)
# ==============================================================================
def find_file(filename: str) -> str:
    """Checks results/, data/processed/, and the main folder for the file."""
    for folder in ["results", os.path.join("data", "processed"), "."]:
        full_path = os.path.join(folder, filename)
        if os.path.exists(full_path):
            return full_path
    raise FileNotFoundError(f"Cannot find {filename} in results/ or data/processed/")


def run_all_benchmarks():
    months = [
        ("APR", find_file("test_predictions_apr.csv"), find_file("rolling_forecasts_apr.npz")),
        ("NOV", find_file("test_predictions_nov.csv"), find_file("rolling_forecasts_nov.npz")),
    ]

    summary_rows = []
    trajectories = {}

    for month_name, csv_path, npz_path in months:
        print(f"\n==================== {month_name} SIMULATION ====================")
        df = pd.read_csv(csv_path)
        npz = np.load(npz_path)

        # 1. Baseline A: No BESS
        df_a = simulate_baseline_no_bess(df, CONFIG)
        kpi_a = compute_monthly_bill(df_a, CONFIG)
        summary_rows.append({"month": month_name, "method": "Baseline A: No BESS", **kpi_a})

        # 2. Baseline B: Rule-Based
        df_b = simulate_baseline_rule_based(df, CONFIG)
        kpi_b = compute_monthly_bill(df_b, CONFIG)
        summary_rows.append({"month": month_name, "method": "Baseline B: Rule-Based", **kpi_b})

        # 3. Baseline C: Rolling LP + MSE Forecast
        df_c = simulate_rolling_lp(
            df, npz["load_mse"], npz["pv"], CONFIG, label=f"{month_name}-LP-MSE"
        )
        kpi_c = compute_monthly_bill(df_c, CONFIG)
        summary_rows.append({"month": month_name, "method": "Baseline C: LP (MSE Fcst)", **kpi_c})

        # 4. Proposed: Rolling LP + Peak-Aware Quantile Forecast
        df_p = simulate_rolling_lp(
            df, npz["load_peak_aware"], npz["pv"], CONFIG, label=f"{month_name}-LP-PeakAware"
        )
        kpi_p = compute_monthly_bill(df_p, CONFIG)
        summary_rows.append({"month": month_name, "method": "Proposed: LP (Peak-Aware)", **kpi_p})

        # 5. Oracle Upper Bound (Perfect Foresight LP)
        N = len(df)
        H = CONFIG["horizon_steps"]
        load_act_mat = np.zeros((N, H))
        pv_act_mat = np.zeros((N, H))
        la = df["load_actual_kw"].to_numpy()
        pa = df["pv_actual_kw"].to_numpy()
        for t in range(N):
            idx_h = np.minimum(np.arange(t, t + H), N - 1)
            load_act_mat[t] = la[idx_h]
            pv_act_mat[t] = pa[idx_h]

        df_o = simulate_rolling_lp(
            df, load_act_mat, pv_act_mat, CONFIG, label=f"{month_name}-LP-Oracle"
        )
        kpi_o = compute_monthly_bill(df_o, CONFIG)
        summary_rows.append({"month": month_name, "method": "Oracle: LP (Perfect Fcst)", **kpi_o})

        trajectories[month_name] = {
            "No BESS": df_a,
            "Rule-Based": df_b,
            "LP (MSE)": df_c,
            "LP (Peak-Aware)": df_p,
            "Oracle": df_o,
        }

    summary_df = pd.DataFrame(summary_rows)
    out_path = "results/optimization_summary.csv" if os.path.isdir("results") else "optimization_summary.csv"
    summary_df.to_csv(out_path, index=False)
    print("\n==================== SUMMARY RESULTS ====================")
    print(summary_df.to_string(index=False))
    return summary_df, trajectories


if __name__ == "__main__":
    run_all_benchmarks()