"""Scoring logic shared by the model endpoint and the daily scoring Job.

Both call score_batch(), so a batch gets exactly the same risk, status and
drivers whichever way it's scored.
"""

import os

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

import features

MODEL_NAME = os.environ.get("MODEL_NAME", "AbA-Batch-Viability-LogReg")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "latest")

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
}


def resolve_version(name: str = MODEL_NAME, version: str = MODEL_VERSION) -> str:
    """The actual version number, so every score records exactly which model made it."""
    if str(version).isdigit():
        return str(version)
    versions = mlflow.tracking.MlflowClient().search_model_versions(f"name='{name}'")
    if not versions:
        raise RuntimeError(f"No versions of '{name}' found in the Model Registry.")
    return str(max(int(v.version) for v in versions))


def load_model(name: str = MODEL_NAME, version: str = MODEL_VERSION):
    """Load a registered model. Returns (model, resolved version number)."""
    resolved = resolve_version(name, version)
    return mlflow.sklearn.load_model(f"models:/{name}/{resolved}"), resolved


def prepare_readings(batch_id: str, readings: pd.DataFrame) -> pd.DataFrame:
    df = readings.copy()
    df["batch_id"] = batch_id
    for col in ["feed_volume_l", "agitation_rpm", *features.LAB_COLUMNS]:
        if col not in df:
            df[col] = np.nan if col in features.LAB_COLUMNS else 0.0
    return features.clean(df)


def _label(feature: str, scaled_value: float) -> str:
    if feature.startswith("lot_"):
        return f"Raw material lot {feature[4:]}"
    base = DRIVER_LABELS.get(feature, feature.replace("_", " ").capitalize())
    return f"{base} ({'higher' if scaled_value > 0 else 'lower'} than usual)"


def top_drivers(model, X: pd.DataFrame, n: int = 3) -> list:
    """Features pushing this batch's risk up the most, compared with the training batches."""
    est = model.named_steps["model"]
    scaled = model.named_steps["scale"].transform(X)[0] if "scale" in model.named_steps else X.values[0]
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


def status_for(risk: float) -> str:
    return "High risk" if risk >= HIGH_RISK else "Watch" if risk >= WATCH else "On track"


def score_batch(model, batch_id: str, readings: pd.DataFrame, raw_material_lot=None) -> dict:
    """Risk of failing QC for one batch, as of the latest day in its readings."""
    process = prepare_readings(batch_id, readings)
    records = pd.DataFrame({"batch_id": [batch_id], "raw_material_lot": [raw_material_lot]})
    X = features.build_features(process, records)
    risk = float(model.predict_proba(X)[0, 1])
    status = status_for(risk)
    return {
        "batch_id": batch_id,
        "as_of_day": int(X.iloc[0]["as_of_day"]),
        "risk_of_failure": round(risk, 3),
        "status": status,
        "top_drivers": top_drivers(model, X) if status != "On track" else [],
        "raw_material_lot": raw_material_lot,
    }
