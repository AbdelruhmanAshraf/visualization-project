"""
Data Loading Module for US Accidents Dashboard.
Handles Parquet/CSV loading with memory optimization and caching.
"""
from functools import lru_cache
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

REQUIRED_COLUMNS = [
    "Start_Time", "State", "Severity", "Distance(mi)",
    "Temperature(F)", "Weather_Condition", "Visibility(mi)",
    "City", "County", "Humidity(%)", "Pressure(in)",
    "Wind_Speed(mph)", "Sunrise_Sunset", "Start_Lat", "Start_Lng",
]


@lru_cache(maxsize=1)
def load_data():
    """Load data from Parquet (preferred) or CSV with optimized dtypes."""
    parquet_files = sorted(DATA_DIR.glob("*.parquet"))
    if parquet_files:
        df = pd.read_parquet(parquet_files[0], columns=REQUIRED_COLUMNS)
    else:
        csv_files = sorted(DATA_DIR.glob("*.csv"))
        if not csv_files:
            csv_root = sorted(BASE_DIR.glob("*.csv"))
            if not csv_root:
                raise FileNotFoundError(f"No data file found in {DATA_DIR} or {BASE_DIR}")
            df = pd.read_csv(csv_root[0], usecols=REQUIRED_COLUMNS)
        else:
            df = pd.read_csv(csv_files[0], usecols=REQUIRED_COLUMNS)

    # ── Preprocessing ──
    df["Start_Time"] = pd.to_datetime(df["Start_Time"], errors="coerce")
    df = df.dropna(subset=["Start_Time"])
    df = df.drop_duplicates()

    for col in ["Severity", "Distance(mi)", "Temperature(F)", "Visibility(mi)",
                 "Humidity(%)", "Pressure(in)", "Wind_Speed(mph)"]:
        # Cast to object first — Parquet may store as category, blocking to_numeric
        df[col] = pd.to_numeric(df[col].astype(object), errors="coerce")

    df = df.dropna(subset=["Severity"])
    df["Severity"] = df["Severity"].astype("int8")

    df["Year"] = df["Start_Time"].dt.year.astype("int16")
    df["Month"] = df["Start_Time"].dt.month.astype("int8")
    df["Hour"] = df["Start_Time"].dt.hour.astype("int8")
    df["DayOfWeek"] = df["Start_Time"].dt.day_name()

    for col in ["Temperature(F)", "Visibility(mi)", "Distance(mi)",
                 "Humidity(%)", "Pressure(in)", "Wind_Speed(mph)"]:
        med = df[col].median()
        df[col] = df[col].fillna(med if not pd.isna(med) else 0).astype("float32")

    for col in ["Weather_Condition", "City", "State", "County"]:
        # Convert to plain str FIRST — Parquet category columns reject new fillna values
        df[col] = df[col].astype(object).fillna("Unknown").astype(str).str.strip()

    df["Sunrise_Sunset"] = df["Sunrise_Sunset"].astype(object).fillna("Unknown").astype(str).str.strip()

    df = df[df["Visibility(mi)"] >= 0]
    df = df[df["Temperature(F)"] > -100]

    df["Time_of_Day"] = pd.cut(
        df["Hour"], bins=[-1, 5, 11, 17, 23],
        labels=["Night", "Morning", "Afternoon", "Evening"],
    ).astype(str)

    for col in ["State", "City", "County", "Weather_Condition",
                 "Sunrise_Sunset", "DayOfWeek", "Time_of_Day"]:
        df[col] = df[col].astype("category")

    return df


def generate_insights(df):
    """Generate dynamic text insights from filtered data."""
    if df.empty:
        return ["No data available for the selected filters."]
    insights = []
    n = len(df)
    top_state = df["State"].value_counts().index[0]
    top_state_pct = df["State"].value_counts().iloc[0] / n * 100
    insights.append(f"🏆 **{top_state}** leads with {top_state_pct:.1f}% of all accidents in this selection.")

    peak_hour = df["Hour"].value_counts().index[0]
    insights.append(f"⏰ Peak accident hour is **{peak_hour}:00** — likely rush-hour traffic.")

    avg_sev = df["Severity"].mean()
    insights.append(f"📊 Average severity is **{avg_sev:.2f}** (scale 1–4).")

    if "Sunrise_Sunset" in df.columns:
        day_n = (df["Sunrise_Sunset"] == "Day").sum()
        night_n = (df["Sunrise_Sunset"] == "Night").sum()
        if day_n + night_n > 0:
            day_pct = day_n / (day_n + night_n) * 100
            insights.append(f"☀️ **{day_pct:.0f}%** of accidents occur during daylight.")

    top_weather = df["Weather_Condition"].value_counts().index[0]
    insights.append(f"🌤️ Most common weather: **{top_weather}**.")

    if df["Year"].nunique() > 1:
        yearly = df.groupby("Year").size()
        last_yr, prev_yr = yearly.index[-1], yearly.index[-2]
        change = (yearly[last_yr] - yearly[prev_yr]) / yearly[prev_yr] * 100
        direction = "📈 increased" if change > 0 else "📉 decreased"
        insights.append(f"{direction} by **{abs(change):.1f}%** from {prev_yr} to {last_yr}.")

    return insights
