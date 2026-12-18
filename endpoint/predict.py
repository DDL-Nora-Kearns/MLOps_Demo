"""Scoring function for the batch viability Domino endpoint.

Deploy as a Domino endpoint with:
    File:      endpoint/predict.py
    Function:  predict

The model is loaded once, when the endpoint starts, from the Model Registry.
Pin the approved version with the MODEL_VERSION environment variable on the
endpoint, so the endpoint only ever serves the version Quality signed off.

Two ways to call it:

1. Send the batch's hourly readings (works anywhere):
    {"data": {"batch_id": "B-2417", "raw_material_lot": "LOT-121",
              "readings": [{"run_day": 1, "hour": 0, "dissolved_oxygen_pct": 40.1, ...}, ...]}}

   `readings` can also be columns: {"run_day": [1, 1, ...], "hour": [0, 1, ...], ...}

2. Send just the batch ID, if the endpoint can see the live batch folder
   (set BATCH_LIVE_DIR on the endpoint):
    {"data": {"batch_id": "B-2417"}}

Response:
    {"batch_id": "B-2417", "as_of_day": 5, "risk_of_failure": 0.93, "status": "High risk",
     "top_drivers": [...], "model_name": "batch-viability", "model_version": "1"}
"""

import os
import sys
from pathlib import Path

import mlflow.sklearn
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import features  # noqa: E402  (the same feature code used in training)

MODEL_NAME = os.environ.get("MODEL_NAME", "batch-viability")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "latest")
LIVE_DIR = os.environ.get("BATCH_LIVE_DIR")

# Status bands shown in the Batch Risk Monitor app
HIGH_RISK = 0.60
WATCH = 0.30

DRIVER_LABELS = {
    "do_hours_below_25_d3_4": "Hours of low dissolved oxygen on days 3-4",
    "do_hours_below_25": "Hours of low dissolved oxygen",
    "do_min": "Lowest dissolved oxygen",
    "do_mean": "Average dissolved oxygen",
    "ph_max": "Highest pH",
    "ph_slope_per_day": "pH trend",
    "ph_mean": "Average pH",
    "feed_delay_hours": "Hours of feed delay",
    "feed_count": "Number of feeds",
    "vcd_vs_golden": "Cell density vs. a typical batch",
    "vcd_latest": "Cell density",
    "vcd_growth_rate": "Cell growth rate",
    "viability_latest": "Cell viability",
    "viability_drop": "Drop in viability from its peak",
    "titer_vs_golden": "Titer vs. a typical batch",
    "titer_latest": "Titer",
    "glucose_latest": "Glucose",
    "lactate_latest": "Lactate",
    "temp_mean": "Average temperature",
    "temp_std": "Temperature variability",
    "agitation_mean": "Agitation",
    "as_of_day": "Run day",
}

# Loaded once at startup and kept in memory for every request
MODEL = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{MODEL_VERSION}")


def _readings_frame(batch_id, readings):
    if readings is None:
        if not LIVE_DIR:
            raise ValueError("No 'readings' in the request, and BATCH_LIVE_DIR isn't set on the endpoint.")
        files = sorted((Path(LIVE_DIR) / batch_id).glob(f"{batch_id}_day*.csv"))
        if not files:
            raise ValueError(f"No daily files found for {batch_id} in {LIVE_DIR}.")
        df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    else:
        df = pd.DataFrame(readings)
    df["batch_id"] = batch_id
    for col in ["feed_volume_l", "agitation_rpm", *features.LAB_COLUMNS]:
        if col not in df:
            df[col] = np.nan if col in features.LAB_COLUMNS else 0.0
    return features.clean(df)


def _lot(batch_id, raw_material_lot):
    if raw_material_lot or not LIVE_DIR:
        return raw_material_lot
    records = Path(LIVE_DIR) / "batch_records.csv"
    if records.exists():
        r = pd.read_csv(records).set_index("batch_id")
        if batch_id in r.index:
            return r.loc[batch_id, "raw_material_lot"]
    return None


def _label(feature, scaled_value):
    if feature.startswith("lot_"):
        return f"Raw material lot {feature[4:]}"
    base = DRIVER_LABELS.get(feature, feature.replace("_", " ").capitalize())
    return f"{base} ({'higher' if scaled_value > 0 else 'lower'} than usual)"


def _top_drivers(X, n=3):
    """Features pushing this batch's risk up the most."""
    est = MODEL.named_steps["model"]
    scaled = MODEL.named_steps["scale"].transform(X)[0] if "scale" in MODEL.named_steps else X.values[0]
    if hasattr(est, "coef_"):
        contrib = pd.Series(est.coef_[0] * scaled, index=X.columns)
    else:  # tree models: fall back to overall importance
        contrib = pd.Series(est.feature_importances_, index=X.columns)
    scaled = pd.Series(scaled, index=X.columns)
    contrib = contrib.drop(labels=["as_of_day"])
    top = contrib[contrib > 0].sort_values(ascending=False).head(n)
    return [{"feature": f, "label": _label(f, scaled[f]),
             "value": round(float(X.iloc[0][f]), 3), "contribution": round(float(c), 3)}
            for f, c in top.items()]


def predict(batch_id, raw_material_lot=None, readings=None):
    """Score one running batch. Returns its risk of failing QC, a status and the main drivers."""
    process = _readings_frame(batch_id, readings)
    lot = _lot(batch_id, raw_material_lot)
    records = pd.DataFrame({"batch_id": [batch_id], "raw_material_lot": [lot]})

    X = features.build_features(process, records)   # as of the latest day in the readings
    risk = float(MODEL.predict_proba(X)[0, 1])
    status = "High risk" if risk >= HIGH_RISK else "Watch" if risk >= WATCH else "On track"

    return {
        "batch_id": batch_id,
        "as_of_day": int(X.iloc[0]["as_of_day"]),
        "risk_of_failure": round(risk, 3),
        "status": status,
        "top_drivers": _top_drivers(X) if status != "On track" else [],
        "raw_material_lot": lot,
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
    }
