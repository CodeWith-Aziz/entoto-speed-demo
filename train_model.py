from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Entoto_to_Kality_190119.csv"
MODEL_PATH = ROOT / "model.pkl"
BINS_PATH = ROOT / "training_bins.csv"
FEATURES = ["grade_percent", "distance_km"]


def haversine_steps_m(latitude_deg: np.ndarray, longitude_deg: np.ndarray) -> np.ndarray:
    lat = np.radians(latitude_deg)
    lon = np.radians(longitude_deg)
    dlat = np.diff(lat)
    dlon = np.diff(lon)
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon / 2) ** 2
    steps = 2 * 6_371_000 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return np.r_[0.0, steps]


def prepare_bins(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["datetime"] = pd.to_datetime(df["date time"], errors="coerce")
    df = df.dropna(subset=["datetime", "latitude", "longitude", "altitude(m)", "speed(m/s)"])
    df = df.sort_values("datetime").reset_index(drop=True)
    df["distance_step_m"] = haversine_steps_m(
        df["latitude"].to_numpy(dtype=float), df["longitude"].to_numpy(dtype=float)
    )
    df["distance_from_start_m"] = df["distance_step_m"].cumsum()
    df["time_gap_s"] = df["datetime"].diff().dt.total_seconds()
    df["segment_id"] = (df["time_gap_s"].fillna(0) > 2).cumsum()

    pieces = []
    for segment_id, section in df.groupby("segment_id", sort=True):
        section = section.copy()
        smooth = section["altitude(m)"].rolling(window=11, center=True, min_periods=11).median()
        dx = section["distance_from_start_m"].shift(-5) - section["distance_from_start_m"].shift(5)
        dh = smooth.shift(-5) - smooth.shift(5)
        section["grade_percent"] = 100 * dh / dx
        section.loc[dx < 20, "grade_percent"] = np.nan
        section["distance_bin_m"] = (section["distance_from_start_m"] // 100) * 100
        section["segment_id"] = int(segment_id)
        pieces.append(section)

    prepared = pd.concat(pieces, ignore_index=True)
    bins = (
        prepared.dropna(subset=["grade_percent"])
        .groupby(["segment_id", "distance_bin_m"], as_index=False)
        .agg(
            grade_percent=("grade_percent", "median"),
            speed_m_s=("speed(m/s)", "median"),
            point_count=("speed(m/s)", "count"),
        )
    )
    bins = bins[bins["point_count"] >= 3].copy()
    bins["distance_km"] = bins["distance_bin_m"] / 1000
    return bins.sort_values(["distance_bin_m", "segment_id"]).reset_index(drop=True)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"GPS CSV not found: {DATA_PATH}")

    bins = prepare_bins(DATA_PATH)
    if len(bins) < 10:
        raise ValueError(f"Only {len(bins)} usable 100 m sections were found.")

    cut = max(1, min(len(bins) - 1, int(len(bins) * 0.7)))
    train, test = bins.iloc[:cut], bins.iloc[cut:]
    x_train, y_train = train[FEATURES], train["speed_m_s"]
    x_test, y_test = test[FEATURES], test["speed_m_s"]

    baseline = DummyRegressor(strategy="median").fit(x_train, y_train)
    baseline_pred = baseline.predict(x_test)
    check_model = RandomForestRegressor(
        n_estimators=300, max_depth=3, min_samples_leaf=5, random_state=42
    ).fit(x_train, y_train)
    check_pred = check_model.predict(x_test)

    metrics = {
        "baseline_mae_m_s": float(mean_absolute_error(y_test, baseline_pred)),
        "baseline_rmse_m_s": float(np.sqrt(mean_squared_error(y_test, baseline_pred))),
        "baseline_r2": float(r2_score(y_test, baseline_pred)),
        "forest_mae_m_s": float(mean_absolute_error(y_test, check_pred)),
        "forest_rmse_m_s": float(np.sqrt(mean_squared_error(y_test, check_pred))),
        "forest_r2": float(r2_score(y_test, check_pred)),
        "validation_split": "first 70% of route for training; final 30% for testing",
    }

    final_model = RandomForestRegressor(
        n_estimators=300, max_depth=3, min_samples_leaf=5, random_state=42
    ).fit(bins[FEATURES], bins["speed_m_s"])

    payload = {
        "model": final_model,
        "features": FEATURES,
        "target": "speed_m_s",
        "metrics": metrics,
        "training_sections": int(len(bins)),
        "grade_min": float(bins["grade_percent"].min()),
        "grade_max": float(bins["grade_percent"].max()),
        "distance_min_km": float(bins["distance_km"].min()),
        "distance_max_km": float(bins["distance_km"].max()),
        "notice": "Exploratory estimate from one GPS trip; not a safe-speed recommendation.",
    }
    with MODEL_PATH.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    bins.to_csv(BINS_PATH, index=False)

    print(f"Usable 100 m sections: {len(bins)}")
    print("Holdout metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved training summary: {BINS_PATH}")


if __name__ == "__main__":
    main()
