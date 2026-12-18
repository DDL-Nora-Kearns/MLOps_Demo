"""Scoring function for the batch viability Domino endpoint (on-demand scoring).

Deploy as a Domino endpoint with:
    File:      endpoint/predict.py
    Function:  predict

The model is loaded once, when the endpoint starts, from the Model Registry.
Pin the approved version with the MODEL_VERSION environment variable on the
endpoint, so it only ever serves the version Quality signed off. Scoring uses
src/scoring.py, the same code as the daily scoring Job.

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
     "top_drivers": [...], "model_name": "AbA-Batch-Viability-LogReg", "model_version": "1"}
"""

import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import scoring  # noqa: E402  (shared with the daily scoring Job)

LIVE_DIR = os.environ.get("BATCH_LIVE_DIR")

# Loaded once at startup and kept in memory for every request
MODEL, MODEL_VERSION = scoring.load_model()


def _live_readings(batch_id):
    if not LIVE_DIR:
        raise ValueError("No 'readings' in the request, and BATCH_LIVE_DIR isn't set on the endpoint.")
    files = sorted((Path(LIVE_DIR) / batch_id).glob(f"{batch_id}_day*.csv"))
    if not files:
        raise ValueError(f"No daily files found for {batch_id} in {LIVE_DIR}.")
    return pd.concat((pd.read_csv(f) for f in files), ignore_index=True)


def _live_lot(batch_id):
    records = Path(LIVE_DIR or "") / "batch_records.csv"
    if LIVE_DIR and records.exists():
        r = pd.read_csv(records).set_index("batch_id")
        if batch_id in r.index:
            return r.loc[batch_id, "raw_material_lot"]
    return None


def predict(batch_id, raw_material_lot=None, readings=None):
    """Score one running batch. Returns its risk of failing QC, a status and the main drivers."""
    df = _live_readings(batch_id) if readings is None else pd.DataFrame(readings)
    lot = raw_material_lot or _live_lot(batch_id)
    result = scoring.score_batch(MODEL, batch_id, df, lot)
    return {**result, "model_name": scoring.MODEL_NAME, "model_version": MODEL_VERSION}
