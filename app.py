from pathlib import Path
import pickle
import re
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

def norm(x):
    return re.sub(r"[^a-z0-9]+", "_", str(x).strip().lower()).strip("_")

def haversine(lat, lon):
    lat, lon = np.radians(lat.to_numpy(float)), np.radians(lon.to_numpy(float))
    p_lat, p_lon = np.r_[lat[0], lat[:-1]], np.r_[lon[0], lon[:-1]]
    a = np.sin((lat-p_lat)/2)**2 + np.cos(p_lat)*np.cos(lat)*np.sin((lon-p_lon)/2)**2
    a[0] = 0
    return 2 * 6371000 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

def prepare(upload, model, mae_kmh):
    raw = pd.read_csv(upload)
    raw.columns = [norm(c) for c in raw.columns]
    cols = set(raw.columns)
    def find(*names): return next((n for n in names if n in cols), None)
    elev = find("elevation_m", "altitude_m", "altitude", "elevation")
    if not elev: raise ValueError("Need elevation_m or altitude(m).")
    dist = find("distance_from_start_m", "distance_m", "distance_km")
    lat, lon = find("latitude", "lat"), find("longitude", "lon", "lng")
    time = find("datetime", "date_time", "time_utc", "time")
    if dist:
        d = pd.to_numeric(raw[dist], errors="coerce")
        if dist == "distance_km": d *= 1000
    elif lat and lon:
        if time:
            raw[time] = pd.to_datetime(raw[time], errors="coerce")
            raw = raw.sort_values(time).reset_index(drop=True)
        la, lo = pd.to_numeric(raw[lat], errors="coerce"), pd.to_numeric(raw[lon], errors="coerce")
        d = pd.Series(np.cumsum(haversine(la, lo)))
    else: raise ValueError("Need distance_from_start_m / distance_km or latitude and longitude.")
    out = pd.DataFrame({"distance_m": d, "elevation_m": pd.to_numeric(raw[elev], errors="coerce")})
    speed = find("speed_m_s", "speed_m_per_s")
    speed_kmh = find("speed_km_per_h", "speed_km_h", "speed_kmh")
    if speed: out["recorded_speed_km_h"] = pd.to_numeric(raw[speed], errors="coerce") * 3.6
    elif speed_kmh: out["recorded_speed_km_h"] = pd.to_numeric(raw[speed_kmh], errors="coerce")
    grade = find("grade_percent", "grade_pct", "slope_percent", "slope_pct")
    if grade: out["grade_percent"] = pd.to_numeric(raw[grade], errors="coerce")
    out = out.dropna(subset=["distance_m", "elevation_m"]).sort_values("distance_m")
    if len(out) < 3: raise ValueError("Need at least 3 rows with valid distance and elevation.")
    out["elevation_m"] = out["elevation_m"].rolling(11, center=True, min_periods=1).median()
    out["distance_m"] = (out["distance_m"] // 100) * 100
    agg = {"elevation_m": "median"}
    for c in ("recorded_speed_km_h", "grade_percent"):
        if c in out: agg[c] = "median"
    out = out.groupby("distance_m", as_index=False).agg(agg).sort_values("distance_m")
    if "grade_percent" not in out or out["grade_percent"].isna().any():
        derived = pd.Series(np.gradient(out.elevation_m, out.distance_m) * 100, index=out.index)
        out["grade_percent"] = out["grade_percent"].combine_first(derived) if "grade_percent" in out else derived
    out["distance_km"] = out.distance_m / 1000
    out["model_estimated_speed_km_h"] = model.predict(out[["grade_percent", "distance_km"]]) * 3.6
    out["suggested_low_km_h"] = (out["model_estimated_speed_km_h"] - mae_kmh).clip(lower=0)
    out["suggested_high_km_h"] = out["model_estimated_speed_km_h"] + mae_kmh
    return out

def add_grade_band(profile):
    edges = [-np.inf, -5, -2, 0, 2, np.inf]
    labels = ["Steep downhill (< -5%)", "Moderate downhill (-5% to -2%)", "Gentle downhill (-2% to 0%)", "Gentle uphill (0% to 2%)", "Steeper uphill (> 2%)"]
    profile["grade_band"] = pd.cut(profile["grade_percent"], bins=edges, labels=labels, right=False)
    return profile

def show(profile, title, elev_col):
    profile = add_grade_band(profile.copy())
    st.subheader(title)
    st.caption("Suggested ranges use the model estimate ± its holdout MAE. This is a rough error band, not a confidence interval or safe-speed recommendation.")
    st.line_chart(profile.set_index("distance_km")[[elev_col]], y_label="Smoothed elevation (m)")
    speed_cols = ["model_estimated_speed_km_h", "suggested_low_km_h", "suggested_high_km_h"]
    if "recorded_speed_km_h" in profile: speed_cols.insert(0, "recorded_speed_km_h")
    view = profile.set_index("distance_km")[speed_cols].rename(columns={"recorded_speed_km_h":"Recorded speed (km/h)", "model_estimated_speed_km_h":"Model estimate (km/h)", "suggested_low_km_h":"Suggested range low (km/h)", "suggested_high_km_h":"Suggested range high (km/h)"})
    st.line_chart(view, y_label="Speed (km/h)")
    st.markdown("**Piecewise speed ranges by grade band**")
    table = profile.groupby("grade_band", observed=False).agg(sections=("grade_percent", "size"), median_grade_percent=("grade_percent", "median"), typical_model_speed_km_h=("model_estimated_speed_km_h", "median"), suggested_low_km_h=("suggested_low_km_h", "median"), suggested_high_km_h=("suggested_high_km_h", "median")).dropna(subset=["median_grade_percent"])
    st.dataframe(table.round(1), use_container_width=True)
    with st.expander("View section data"): st.dataframe(profile, use_container_width=True)
    return profile

st.set_page_config(page_title="Entoto–Kality speed study", page_icon="⛰️", layout="centered")
st.title("Entoto–Kality speed study")
st.caption("Training route outputs appear first. Upload another CSV below for the same analysis.")
st.warning("Model output is an illustrative scenario, not an optimal or safe driving speed. Its one-trip holdout performance was close to a median-speed baseline.")
with (ROOT / "model.pkl").open("rb") as f: bundle = pickle.load(f)
mae_kmh = float(bundle["metrics"]["forest_mae_m_s"]) * 3.6
train = pd.read_csv(ROOT / "training_profile.csv")
train["distance_km"] = train.distance_bin_m / 1000
train["model_estimated_speed_km_h"] = bundle["model"].predict(train[["grade_percent", "distance_km"]]) * 3.6
train["suggested_low_km_h"] = (train["model_estimated_speed_km_h"] - mae_kmh).clip(lower=0)
train["suggested_high_km_h"] = train["model_estimated_speed_km_h"] + mae_kmh
st.caption(f"Holdout MAE {bundle['metrics']['forest_mae_m_s']:.2f} m/s ({mae_kmh:.1f} km/h); R² {bundle['metrics']['forest_r2']:.2f}; {bundle['training_sections']} training sections of 100 m.")
st.subheader("Training trip: Entoto to Kality")
show(train, "Training trip graphs", "elevation_m")
upload = st.file_uploader("Upload another route CSV", type=["csv"], help="Use distance_from_start_m or distance_km, or latitude and longitude; and elevation_m or altitude(m). Speed is optional.")
if upload:
    try:
        prof = prepare(upload, bundle["model"], mae_kmh)
        show(prof, "Uploaded trip graphs", "elevation_m")
        st.download_button("Download analyzed route CSV", prof.to_csv(index=False).encode(), "route_speed_analysis.csv", "text/csv")
    except Exception as e: st.error(f"Could not analyze this CSV: {e}")
