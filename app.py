from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pkl"

st.set_page_config(page_title="Entoto–Kality Speed Study", page_icon="⛰️", layout="centered")
st.title("Entoto–Kality speed study")
st.caption("Class project demo: grade and route position compared with speed recorded on one GPS trip.")
st.warning(
    "This model is exploratory and performed about as well as a median-speed baseline. "
    "It is not a safe-speed calculator or driving advice."
)

if not MODEL_PATH.exists():
    st.error("The model file is missing. Run `python train_model.py` first.")
    st.stop()

with MODEL_PATH.open("rb") as f:
    bundle = pickle.load(f)

model = bundle["model"]
min_grade = bundle["grade_min"]
max_grade = bundle["grade_max"]
min_distance = bundle["distance_min_km"]
max_distance = bundle["distance_max_km"]

st.subheader("Explore the model")
st.write("Enter a grade and route distance to see the speed estimate learned from the trip.")
col1, col2 = st.columns(2)
with col1:
    grade = st.number_input(
        "Road grade (%)",
        min_value=float(min_grade),
        max_value=float(max_grade),
        value=float(max(min_grade, min(0.0, max_grade))),
        step=0.1,
        help="Negative grade is downhill in the logged direction of travel.",
    )
with col2:
    distance_km = st.number_input(
        "Distance from trip start (km)",
        min_value=float(min_distance),
        max_value=float(max_distance),
        value=float((min_distance + max_distance) / 2),
        step=0.1,
    )

if st.button("Estimate recorded speed", type="primary"):
    sample = pd.DataFrame([{"grade_percent": grade, "distance_km": distance_km}])
    speed_m_s = float(model.predict(sample)[0])
    st.metric("Estimated recorded speed", f"{speed_m_s:.2f} m/s", f"{speed_m_s * 3.6:.1f} km/h")

st.subheader("Holdout check")
metrics = bundle["metrics"]
metric_cols = st.columns(3)
metric_cols[0].metric("Baseline MAE", f"{metrics['baseline_mae_m_s']:.2f} m/s")
metric_cols[1].metric("Forest MAE", f"{metrics['forest_mae_m_s']:.2f} m/s")
metric_cols[2].metric("Forest R²", f"{metrics['forest_r2']:.2f}")
st.caption(
    f"Validation used {bundle['validation_split']}. Training used {bundle['training_sections']} "
    "100 m sections from one trip. Results may not transfer to another trip, vehicle, road, or conditions."
)
