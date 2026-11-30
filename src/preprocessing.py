"""Data loading, cleaning, merging and feature engineering.

All decisions documented here are justified in the methodology section of
report/project_report.md. Nothing in this module looks at the test period
when making a choice: the only fitted quantities (none at present) would be
estimated on the training split inside the notebooks.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

ENERGY_FILE = "corrected_daily_energy_met_MU.csv"
WEATHER_FILE = "West_Bengal.csv"
STATE = "West Bengal"
TARGET = "energy_met_MU"

# Nationwide COVID-19 lockdown in India (phases 1-4): 25 Mar 2020 - 31 May 2020.
LOCKDOWN = ("2020-03-25", "2020-05-31")

# Landfalling cyclones that affected West Bengal and coincide with the
# largest negative anomalies found in the inspection step (kept, flagged).
CYCLONE_DAYS = {
    "2019-05-04": "Cyclone Fani",
    "2020-05-21": "Cyclone Amphan",
    "2020-05-22": "Cyclone Amphan",
    "2021-05-26": "Cyclone Yaas",
    "2021-05-27": "Cyclone Yaas",
}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_energy(path: Path | None = None) -> pd.DataFrame:
    """Read the wide-format state energy file and parse its M/D/YYYY dates."""
    path = path or RAW / ENERGY_FILE
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    return df


def load_weather(path: Path | None = None) -> pd.DataFrame:
    """Read the West Bengal ERA5-derived daily weather file (ISO dates)."""
    path = path or RAW / WEATHER_FILE
    df = pd.read_csv(path, parse_dates=["date"])
    return df


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def deduplicate_energy(energy: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Return a one-row-per-date West Bengal series and a duplicate report.

    The energy file repeats 55 dates. For West Bengal the repeated values are
    identical in 49 cases and differ slightly in 6. Repeats are collapsed to
    their mean, which equals the single value when they agree.
    """
    dup_mask = energy["date"].duplicated(keep=False)
    report = (
        energy.loc[dup_mask, ["date", STATE]]
        .groupby("date")[STATE]
        .agg(n_rows="size", n_distinct="nunique", min="min", max="max")
        .reset_index()
    )
    series = energy.groupby("date")[STATE].mean().rename(TARGET)
    return series, report


def kelvin_to_celsius(x):
    return x - 273.15


def clean_weather(weather: pd.DataFrame) -> pd.DataFrame:
    """Convert units and derive physically meaningful variables.

    * Temperatures, dew points and UTCI are stored in kelvin -> degC.
    * Surface solar radiation follows the ERA5 hourly-accumulation convention
      (J m^-2 per hour); dividing by 3600 s gives an average flux in W m^-2.
      This unit interpretation is an assumption based on the magnitudes.
    * Wind speed is computed from the daily-mean u and v components, i.e. the
      magnitude of the mean wind vector (a lower bound on mean wind speed).
    """
    w = pd.DataFrame({"date": weather["date"]})
    for stat in ("min", "mean", "max"):
        w[f"temp_{stat}_C"] = kelvin_to_celsius(weather[f"2m_temperature_{stat}"])
        w[f"dewpoint_{stat}_C"] = kelvin_to_celsius(weather[f"2m_dewpoint_temperature_{stat}"])
        w[f"utci_{stat}_C"] = kelvin_to_celsius(weather[f"utci_{stat}"])
    w["solar_mean_Wm2"] = weather["surface_solar_radiation_downwards_mean"] / 3600.0
    w["cloud_mean_frac"] = weather["total_cloud_cover_mean"]
    w["wind_u_mean"] = weather["10m_u_component_of_wind_mean"]
    w["wind_v_mean"] = weather["10m_v_component_of_wind_mean"]
    w["wind_speed_mean"] = np.hypot(w["wind_u_mean"], w["wind_v_mean"])
    w["temp_range_C"] = w["temp_max_C"] - w["temp_min_C"]
    w["dewpoint_depression_C"] = w["temp_mean_C"] - w["dewpoint_mean_C"]
    return w


# --------------------------------------------------------------------------- #
# Merge
# --------------------------------------------------------------------------- #
def merge_energy_weather(energy_series: pd.Series, weather_clean: pd.DataFrame):
    """Validated one-to-one inner merge on calendar date.

    Returns the merged frame and a dictionary of merge diagnostics.
    """
    e = energy_series.reset_index()
    diag = {
        "energy_rows_after_dedup": len(e),
        "weather_rows": len(weather_clean),
        "energy_dates_without_weather": int((~e["date"].isin(weather_clean["date"])).sum()),
    }
    merged = e.merge(weather_clean, on="date", how="inner", validate="one_to_one")
    diag["merged_rows"] = len(merged)
    # drop days where core weather is missing (only the final day of the record)
    core = ["temp_mean_C", "dewpoint_mean_C", "solar_mean_Wm2", "cloud_mean_frac", "wind_speed_mean"]
    n_before = len(merged)
    merged = merged.dropna(subset=core).reset_index(drop=True)
    diag["rows_dropped_missing_core_weather"] = n_before - len(merged)
    diag["final_rows"] = len(merged)
    diag["duplicated_dates_after_merge"] = int(merged["date"].duplicated().sum())
    diag["start"] = str(merged["date"].min().date())
    diag["end"] = str(merged["date"].max().date())
    return merged, diag


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar and event features. All are known in advance (no leakage)."""
    out = df.copy()
    d = out["date"]
    out["year"] = d.dt.year
    out["month"] = d.dt.month
    out["dayofyear"] = d.dt.dayofyear
    out["dayofweek"] = d.dt.dayofweek  # Monday=0
    out["is_sunday"] = (out["dayofweek"] == 6).astype(int)
    # long-term trend in years since the first observation (2013-01-01)
    out["trend_years"] = (d - pd.Timestamp("2013-01-01")).dt.days / 365.25
    # annual harmonics: smooth seasonality without month dummies
    ang = 2 * np.pi * out["dayofyear"] / 365.25
    out["doy_sin"] = np.sin(ang)
    out["doy_cos"] = np.cos(ang)
    out["lockdown"] = d.between(*LOCKDOWN).astype(int)
    out["cyclone"] = d.dt.strftime("%Y-%m-%d").isin(CYCLONE_DAYS).astype(int)
    out["season"] = out["month"].map(
        {12: "Winter", 1: "Winter", 2: "Winter",
         3: "Pre-monsoon", 4: "Pre-monsoon", 5: "Pre-monsoon",
         6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
         10: "Post-monsoon", 11: "Post-monsoon"}
    )
    return out


def build_dataset(save: bool = True):
    """Run the full pipeline: load -> dedup -> clean -> merge -> features."""
    energy = load_energy()
    weather = load_weather()
    series, dup_report = deduplicate_energy(energy)
    wclean = clean_weather(weather)
    merged, diag = merge_energy_weather(series, wclean)
    data = add_calendar_features(merged)
    if save:
        PROCESSED.mkdir(parents=True, exist_ok=True)
        data.to_csv(PROCESSED / "west_bengal_energy_weather.csv", index=False)
    return data, diag, dup_report


# --------------------------------------------------------------------------- #
# Split
# --------------------------------------------------------------------------- #
def chronological_split(df: pd.DataFrame, train_frac=0.70, val_frac=0.15):
    """Split by row order after sorting by date (no shuffling)."""
    df = df.sort_values("date").reset_index(drop=True)
    n = len(df)
    i_tr = int(round(n * train_frac))
    i_va = int(round(n * (train_frac + val_frac)))
    return df.iloc[:i_tr].copy(), df.iloc[i_tr:i_va].copy(), df.iloc[i_va:].copy()


def load_processed() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "west_bengal_energy_weather.csv", parse_dates=["date"])
