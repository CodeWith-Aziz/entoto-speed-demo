from __future__ import annotations
import pickle
import re
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pkl"


def norm(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def col(columns, names):
    return next((name for name in names if name in columns), None)


def haversine(lat, lon):
    lat = np.radians(lat.to_numpy(dtype=float))
    lon = np.radians(lon.to_numpy(dtype=float))
    prev_lat, prev_lon = np.r_[lat[0], lat[:-1]], np.r_[lon[0], lon[:-1]]
    dlat, dlon = lat - prev_lat, lon - prev_lon
    a = np.sin(dlat / 2) ** 2 + np.cos(prev_lat) * np.cos(lat) * np.sin(dlon / 2) ** 2
    a[0] = 0.0
    return 2 * 6_371_000 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def prepare(upload, model):
    raw = pd.read_csv(upload)
    raw.columns = [norm(x) for x in raw.columns]
    names = set(raw.columns)
    time_col = col(names, ("datetime", "date_time", "time_utc", "time"))
    elev_col = col(names, ("elevation_m", "altitude_m", "altitude", "elevation", "altitude_meters"))
    if not elev_col:
        raise ValueError("Need elevation_m or altitude(m).")
    dist_col = col(names, ("distance_from_start_m", "distance_m", "distance_km"))
    lat_col, lon_col = col(names, ("latitude", "lat")), col(names, ("longitude", "lon", "lng"))
    if dist_col:
        distance = pd.to_numeric(raw[dist_col], errors="coerce")
        if dist_col == "distance_km":
            distance *= 1000
    elif lat_col and lon_col:
        if time_col:
            raw[time_col] = pd.to_datetime(raw[time_col], errors="coerce")
            raw = raw.sort_values(time_col).reset_index(drop=True)
        lat, lon = pd.to_numeric(raw[lat_col], errors="coerce"), pd.to_numeric(raw[lon_col], errors="coerce")
        if lat.isna().any() or lon.isna().any():
            raise ValueError("Latitude and longitude must be present on each row.")
        distance = pd.Series(np.cumsum(haversine(lat, lon)))
    else:
        raise ValueError("Need distance_from_start_m / distance_km or latitude and longitude.")

    grade_col = col(names, ("grade_percent", "grade_pct", "slope_percent", "slope_pct"))
    speed_ms = col(names, ("speed_m_s", "speed_m_per_s"))
    speed_kmh = col(names, ("speed_km_per_h", "speed_km_h", "speed_kmh"))
    data = pd.DataFrame({"distance_m": pd.to_numeric(distance, errors="coerce"),
                         "elevation_m": pd.to_numeric(raw[elev_col], errors="coerce")})
    if grade_col:
        data["grade_percent"] = pd.to_numeric(raw[grade_col], errors="coerce")
    if speed_ms:
        data["recorded_speed_km_h"] = pd.to_numeric(raw[speed_ms], errors="coerce") * 3.6
    elif speed_kmh:
        data["recorded_speed_km_h"] = pd.to_numeric(raw[speed_kmh], errors="coerce")
    data = data.dropna(subset=["distance_m", "elevation_m"]).sort_values("distance_m")
    if len(data) < 3:
        raise ValueError("Need at least three rows with valid distance and elevation.")
    data["elevation_m"] = data["elevation_m"].rolling(11, center=True, min_periods=1).median()
    data["distance_bin_m"] = (data["distance_m"] // 100) * 100
    agg = {"elevation_m": "median"}
    for name in ("recorded_speed_km_h", "grade_percent"):
        if name in data:
            agg[name] = "median"
    bins = data.groupby("distance_bin_m", as_index=False).agg(agg).sort_values("distance_bin_m")
    bins = bins.rename(columns={"distance_bin_m": "distance_m"})
    if "grade_percent" not in bins or bins["grade_percent"].isna().any():
        x, h = bins["distance_m"].to_numpy(float), bins["elevation_m"].to_numpy(float)
        if len(bins) < 2 or np.any(np.diff(x) <= 0):
            raise ValueError("Not enough distinct route distance to calculate grade.")
        derived = pd.Series(np.gradient(h, x) * 100, index=bins.index)
        if "grade_percent" in bins:
            bins["grade_percent"] = bins["grade_percent"].combine_first(derived)
        else:
            bins["grade_percent"] = derived
        bins["grade_percent"] = bins["grade_percent"].interpolate(limit_direction="both").fillna(0.0)
    bins["distance_km"] = bins["distance_m"] / 1000
    bins["model_estimated_speed_km_h"] = model.predict(bins[["grade_percent", "distance_km"]]) * 3.6
    return bins.reset_index(drop=True), "recorded_speed_km_h" in bins


st.set_page_config(page_title="Entoto–Kality Speed Study", page_icon="⛰️", layout="centered")
st.title("Entoto–Kality speed study")
st.caption("Upload a route CSV to compare its elevation and recorded speed with the one-trip model.")
st.warning("Model output is an illustrative scenario, not an optimal or safe driving speed. It performed about as well as a median-speed baseline on one trip.")
if not MODEL_PATH.exists():
    st.error("The model file is missing.")
    st.stop()
with MODEL_PATH.open("rb") as f:
    bundle = pickle.load(f)
metrics = bundle["metrics"]
st.caption(f"Holdout MAE {metrics['forest_mae_m_s']:.2f} m/s; R² {metrics['forest_r2']:.2f}; {bundle['training_sections']} 100 m sections from one trip.")
upload = st.file_uploader("Upload a route CSV", type=["csv"], help="Need elevation_m or altitude(m), plus distance_from_start_m / distance_km or latitude and longitude. Speed is optional.")
if upload is None:
    st.info("Upload your GPS CSV. The app accepts the GPS Logger fields altitude(m), speed(m/s), latitude, and longitude.")
    st.stop()
st.caption("Avoid uploading precise location data unless you have permission to share it with this hosted app.")
try:
    profile, has_recorded = prepare(upload, bundle["model"])
except Exception as exc:
    st.error(f"Couldn't read this CSV: {exc}")
    st.stop()
cap = st.number_input("Scenario speed ceiling (km/h)", min_value=5.0, max_value=120.0, value=40.0, step=5.0, help="A what-if ceiling you choose, not a safety recommendation.")
profile["scenario_speed_target_km_h"] = np.minimum(profile["model_estimated_speed_km_h"], cap)
st.subheader("Uploaded route profile")
st.write(f"{len(profile)} sections at 100 m intervals. Scenario target = model estimate capped at your selected ceiling.")
st.line_chart(profile.set_index("distance_km")[["elevation_m"]], y_label="Smoothed elevation (m)")
speed_cols = ["model_estimated_speed_km_h", "scenario_speed_target_km_h"]
if has_recorded:
    speed_cols.insert(0, "recorded_speed_km_h")
view = profile.set_index("distance_km")[speed_cols].rename(columns={"recorded_speed_km_h": "Recorded speed (km/h)", "model_estimated_speed_km_h": "Model estimate (km/h)", "scenario_speed_target_km_h": "Scenario target (km/h)"})
st.line_chart(view, y_label="Speed (km/h)")
st.dataframe(profile, use_container_width=True)
st.download_button("Download analyzed route CSV", profile.to_csv(index=False).encode("utf-8"), file_name="route_speed_analysis.csv", mime="text/csv")
