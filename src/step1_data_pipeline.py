"""
src/step1_data_pipeline.py
Fetches real Coimbatore weather from NASA POWER, simulates a 100 kWp rooftop PV system
using pvlib, loads a commercial building load series from BDG2 (via Git LFS media URL),
aligns everything to 15-minute intervals (35,040 steps/year), and attaches TNERC HT-III tariffs.
"""

from pathlib import Path
import io
import requests
import numpy as np
import pandas as pd
import pvlib
from pvlib.pvsystem import PVSystem
from pvlib.location import Location
from pvlib.modelchain import ModelChain
from pvlib.temperature import TEMPERATURE_MODEL_PARAMETERS

# ==========================================
# 1. PATHS & CONFIGURATION PARAMETERS
# ==========================================
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = DATA_DIR / "dataset_15min.csv"

LAT, LON = 11.0168, 76.9558          # Coimbatore, Tamil Nadu
ALTITUDE = 411                     # meters
TZ = "Asia/Kolkata"
YEAR = 2023                        # Full non-leap historical weather year

PV_CAPACITY_KW = 100.0             # 100 kWp rooftop PV array
TARGET_PEAK_LOAD_KW = 150.0        # Scale commercial building peak load to 150 kW
POWER_FACTOR = 0.95                # Assumed commercial power factor (kW -> kVA)

# TNERC HT-III Commercial Tariff (₹/kWh)
BASE_RATE = 9.40
PEAK_RATE = round(BASE_RATE * 1.25, 4)      # ₹11.75/kWh (+25% surcharge: 06-10, 18-22)
OFFPEAK_RATE = round(BASE_RATE * 0.95, 4)   # ₹8.93/kWh (-5% rebate: 22-05)
DEMAND_RATE_KVA = 608.0                     # ₹608/kVA/month


def fetch_coimbatore_nasa_power(year: int) -> pd.DataFrame:
    """Downloads hourly GHI, DNI, DHI, Air Temp, and Wind Speed for Coimbatore."""
    print(f"[1/4] Fetching Coimbatore weather data ({year}) from NASA POWER API...")
    url = (
        "https://power.larc.nasa.gov/api/temporal/hourly/point"
        f"?parameters=ALLSKY_SFC_SW_DWN,ALLSKY_SFC_SW_DNI,ALLSKY_SFC_SW_DIFF,T2M,WS10M"
        f"&community=RE&longitude={LON}&latitude={LAT}"
        f"&start={year}0101&end={year}1231&format=JSON&time-standard=LST"
    )
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    data = resp.json()["properties"]["parameter"]

    df = pd.DataFrame({
        "ghi": pd.Series(data["ALLSKY_SFC_SW_DWN"]),
        "dni": pd.Series(data["ALLSKY_SFC_SW_DNI"]),
        "dhi": pd.Series(data["ALLSKY_SFC_SW_DIFF"]),
        "temp_air": pd.Series(data["T2M"]),
        "wind_speed": pd.Series(data["WS10M"]),
    })
    df.index = pd.to_datetime(df.index, format="%Y%m%d%H")
    df = df.replace(-999.0, np.nan).interpolate(method="time").bfill().ffill()
    df["ghi"] = df["ghi"].clip(lower=0)
    df["dni"] = df["dni"].clip(lower=0)
    df["dhi"] = df["dhi"].clip(lower=0)
    print(f"      Downloaded {len(df)} hourly weather records.")
    return df


def simulate_pv_generation(weather_15min: pd.DataFrame) -> pd.Series:
    """Simulates AC solar power output (kW) using pvlib ModelChain."""
    print(f"[2/4] Simulating {PV_CAPACITY_KW} kWp Coimbatore rooftop PV with pvlib...")
    site = Location(latitude=LAT, longitude=LON, tz=TZ, altitude=ALTITUDE, name="Coimbatore")

    module_params = {
        "pdc0": PV_CAPACITY_KW * 1000.0,   # Watts DC
        "gamma_pdc": -0.004,               # -0.4% / degC temperature coefficient
    }
    inverter_params = {
        "pdc0": PV_CAPACITY_KW * 1000.0,
        "eta_inv_nom": 0.96,
    }
    temp_params = TEMPERATURE_MODEL_PARAMETERS["sapm"]["open_rack_glass_glass"]

    system = PVSystem(
        surface_tilt=11.0,                 # Optimal tilt matching Coimbatore latitude (~11 deg)
        surface_azimuth=180.0,             # South-facing
        module_parameters=module_params,
        inverter_parameters=inverter_params,
        temperature_model_parameters=temp_params,
    )

    mc = ModelChain(system, site, aoi_model="no_loss", spectral_model="no_loss")
    weather_tz = weather_15min.tz_localize(TZ)
    mc.run_model(weather_tz)

    ac_kw = (mc.results.ac.fillna(0.0).clip(lower=0.0) / 1000.0).tz_localize(None)
    ac_kw.name = "pv_kw"
    print(f"      Peak simulated PV output: {ac_kw.max():.2f} kW | Annual yield: {ac_kw.sum()*0.25:,.0f} kWh")
    return ac_kw


def load_bdg2_commercial_load(target_index: pd.DatetimeIndex) -> pd.Series:
    """
    Loads a commercial building from Building Data Genome Project 2 (BDG2).
    Uses GitHub's Git LFS media endpoint so the full CSV downloads cleanly.
    """
    print("[3/4] Loading commercial building load profile (BDG2)...")
    local_path = DATA_DIR / "electricity_cleaned.csv"
    bdg2_lfs_url = (
        "https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/"
        "master/data/meters/cleaned/electricity_cleaned.csv"
    )

    if not local_path.exists():
        print("      Downloading BDG2 cleaned meter dataset via Git LFS (one-time download)...")
        with requests.get(bdg2_lfs_url, stream=True, timeout=180) as r:
            r.raise_for_status()
            with open(local_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        print("      Saved local copy to data/electricity_cleaned.csv.")

    raw = pd.read_csv(local_path, usecols=range(25), index_col=0, parse_dates=True)

    # Pick a commercial office/education building with minimal missing values
    candidates = [c for c in raw.columns if "office" in c.lower() or "education" in c.lower()]
    if not candidates:
        candidates = list(raw.columns)

    best_col = min(candidates, key=lambda c: raw[c].iloc[:8760].isna().sum())
    series = raw[best_col].iloc[:8760].interpolate(method="time").bfill().ffill()

    hourly_idx = pd.date_range(start=f"{YEAR}-01-01 00:00:00", periods=len(series), freq="1h")
    series.index = hourly_idx

    # Upsample to 15-minute resolution with smooth interpolation + realistic sub-hourly ripple
    load_15m = series.reindex(target_index).interpolate(method="time").bfill().ffill()
    rng = np.random.default_rng(42)
    subhourly_ripple = 1.0 + rng.normal(0.0, 0.035, size=len(load_15m))
    load_15m = (load_15m * subhourly_ripple).clip(lower=5.0)

    # Scale building load so annual peak matches TARGET_PEAK_LOAD_KW (150 kW)
    load_15m = load_15m * (TARGET_PEAK_LOAD_KW / load_15m.max())
    load_15m.name = "load_kw"
    print(f"      Selected BDG2 building: '{best_col}' -> Scaled peak: {load_15m.max():.2f} kW")
    return load_15m


def attach_tnerc_tariff(df: pd.DataFrame) -> pd.DataFrame:
    """Adds TNERC HT-III Commercial Time-of-Day period labels and ₹/kWh rates."""
    print("[4/4] Attaching TNERC HT-III Commercial ToD tariff schedule...")
    hours = df.index.hour

    is_peak = ((hours >= 6) & (hours < 10)) | ((hours >= 18) & (hours < 22))
    is_offpeak = (hours >= 22) | (hours < 5)

    df["tod_period"] = np.where(is_peak, "PEAK", np.where(is_offpeak, "OFF_PEAK", "NORMAL"))
    df["is_peak"] = is_peak.astype(int)
    df["tariff_inr_kwh"] = np.where(
        is_peak, PEAK_RATE, np.where(is_offpeak, OFFPEAK_RATE, BASE_RATE)
    )
    return df


def main():
    weather_hr = fetch_coimbatore_nasa_power(YEAR)

    # Build 15-minute master timestamp index for the full year (35,040 steps)
    idx_15m = pd.date_range(start=f"{YEAR}-01-01 00:00:00", end=f"{YEAR}-12-31 23:45:00", freq="15min")
    weather_15m = weather_hr.reindex(idx_15m).interpolate(method="time").bfill().ffill()

    pv_kw = simulate_pv_generation(weather_15m)
    load_kw = load_bdg2_commercial_load(idx_15m)

    dataset = pd.DataFrame({
        "load_kw": load_kw,
        "pv_kw": pv_kw,
        "temp_air": weather_15m["temp_air"],
        "ghi": weather_15m["ghi"],
    }, index=idx_15m)
    dataset.index.name = "timestamp"

    dataset = attach_tnerc_tariff(dataset)
    dataset.to_csv(OUTPUT_FILE)
    print(f"\nSUCCESS: Saved {len(dataset):,} rows (15-min resolution) to '{OUTPUT_FILE}'.")
    print(dataset.head(5))


if __name__ == "__main__":
    main()