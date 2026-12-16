"""Feature engineering for batch viability.

This is the single place features are calculated. Training (train.py)
and live scoring (the model endpoint) both call build_features(), so a batch
is described the same way in both. If you change a feature, retrain.

A feature row describes one batch *as of* a given run day, using only data
recorded up to the end of that day. Nothing from later in the run, and none
of the outcome columns, is ever used.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SETPOINT_FEED_HOUR = 8
LOW_DO_THRESHOLD = 25.0
LOTS = ["LOT-104", "LOT-109", "LOT-112", "LOT-115", "LOT-118", "LOT-121"]

# Reference ("golden batch") profile: typical viable cell density and titer by run day
# for a healthy batch of this process. Comparing against it lets a day-3 batch be
# judged against a normal day 3 rather than against a day-10 batch.
GOLDEN_VCD = {d: round(18.0 / (1 + np.exp(-(d - 5.0) / 1.2)), 3) for d in range(1, 15)}
GOLDEN_TITER = {d: round(0.028 * sum(GOLDEN_VCD[k] for k in range(1, d + 1)), 3) for d in range(1, 15)}

LAB_COLUMNS = ["viable_cell_density_e6_ml", "viability_pct", "glucose_g_l", "lactate_g_l", "titer_g_l"]

FEATURE_COLUMNS = [
    "as_of_day",
    # hourly sensors
    "do_mean", "do_min", "do_hours_below_25", "do_hours_below_25_d3_4",
    "ph_mean", "ph_max", "ph_slope_per_day",
    "temp_mean", "temp_std", "agitation_mean",
    "feed_count", "feed_delay_hours",
    # daily lab samples (latest available)
    "vcd_latest", "vcd_vs_golden", "vcd_growth_rate", "viability_latest", "viability_drop",
    "glucose_latest", "lactate_latest", "titer_latest", "titer_vs_golden",
    # batch record
] + [f"lot_{lot}" for lot in LOTS]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_historical(data_dir: Path) -> pd.DataFrame:
    """Hourly process data for every finished batch."""
    return clean(pd.read_csv(Path(data_dir) / "historical_batches.csv"))


def load_live(data_dir: Path) -> pd.DataFrame:
    """Hourly process data for running batches, from their per-day files."""
    files = sorted(Path(data_dir).glob("B-*/B-*_day*.csv"))
    if not files:
        return pd.DataFrame()
    return clean(pd.concat((pd.read_csv(f) for f in files), ignore_index=True))


def load_records(data_dir: Path, filename: str = "batch_records.csv") -> pd.DataFrame:
    """Batch details (site, bioreactor, raw material lot). Live batches: batch_records.csv;
    historical batches: historical_batch_records.csv."""
    return pd.read_csv(Path(data_dir) / filename)


def load_outcomes(data_dir: Path) -> pd.DataFrame:
    return pd.read_csv(Path(data_dir) / "batch_outcomes.csv")


def clean(process: pd.DataFrame) -> pd.DataFrame:
    """Basic checks and tidying of raw hourly process data."""
    required = {"batch_id", "run_day", "hour", "dissolved_oxygen_pct", "ph", "temperature_c"}
    missing = required - set(process.columns)
    if missing:
        raise ValueError(f"Process data is missing columns: {sorted(missing)}")
    process = process.drop_duplicates(subset=["batch_id", "run_day", "hour"])
    process = process.sort_values(["batch_id", "run_day", "hour"]).reset_index(drop=True)
    process["t_day"] = process["run_day"] - 1 + process["hour"] / 24.0
    return process


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def _slope(x: pd.Series, y: pd.Series) -> float:
    if len(x) < 2 or np.ptp(x) == 0:
        return 0.0
    return float(np.polyfit(x, y, 1)[0])


def _batch_features(d: pd.DataFrame) -> dict:
    """Features for one batch, from rows already cut to the as-of day."""
    do = d["dissolved_oxygen_pct"]
    early = d[d["run_day"].isin([3, 4])]
    feeds = d[d["feed_volume_l"] > 0]
    samples = d.dropna(subset=["viable_cell_density_e6_ml"]).sort_values("run_day")

    vcd = samples["viable_cell_density_e6_ml"].clip(lower=0.01)
    growth = _slope(samples["run_day"], np.log(vcd)) if len(samples) >= 2 else 0.0

    def latest(col):
        return float(samples[col].iloc[-1]) if len(samples) else np.nan

    last_sample_day = int(samples["run_day"].iloc[-1]) if len(samples) else 1

    return {
        "do_mean": float(do.mean()),
        "do_min": float(do.min()),
        "do_hours_below_25": int((do < LOW_DO_THRESHOLD).sum()),
        "do_hours_below_25_d3_4": int((early["dissolved_oxygen_pct"] < LOW_DO_THRESHOLD).sum()),
        "ph_mean": float(d["ph"].mean()),
        "ph_max": float(d["ph"].max()),
        "ph_slope_per_day": _slope(d["t_day"], d["ph"]),
        "temp_mean": float(d["temperature_c"].mean()),
        "temp_std": float(d["temperature_c"].std(ddof=0)),
        "agitation_mean": float(d["agitation_rpm"].mean()),
        "feed_count": int(len(feeds)),
        "feed_delay_hours": float((feeds["hour"] - SETPOINT_FEED_HOUR).clip(lower=0).sum()),
        "vcd_latest": latest("viable_cell_density_e6_ml"),
        "vcd_vs_golden": latest("viable_cell_density_e6_ml") / GOLDEN_VCD[last_sample_day],
        "vcd_growth_rate": growth,
        "viability_latest": latest("viability_pct"),
        "viability_drop": float(samples["viability_pct"].max() - samples["viability_pct"].iloc[-1]) if len(samples) else 0.0,
        "glucose_latest": latest("glucose_g_l"),
        "lactate_latest": latest("lactate_g_l"),
        "titer_latest": latest("titer_g_l"),
        "titer_vs_golden": latest("titer_g_l") / max(GOLDEN_TITER[last_sample_day], 0.01),
    }


def build_features(process: pd.DataFrame, records: pd.DataFrame, as_of_day=None) -> pd.DataFrame:
    """One feature row per batch, as of `as_of_day`.

    as_of_day=None uses each batch's latest recorded day (what live scoring needs).
    Returns a DataFrame indexed by batch_id with FEATURE_COLUMNS.
    """
    lots = records.set_index("batch_id")["raw_material_lot"]
    rows = []
    for batch_id, d in process.groupby("batch_id", sort=True):
        day = int(d["run_day"].max()) if as_of_day is None else int(as_of_day)
        cut = d[d["run_day"] <= day]
        if cut.empty:
            continue
        row = {"batch_id": batch_id, "as_of_day": day, **_batch_features(cut)}
        lot = lots.get(batch_id)
        for name in LOTS:
            row[f"lot_{name}"] = 1.0 if lot == name else 0.0
        rows.append(row)
    return pd.DataFrame(rows).set_index("batch_id")[FEATURE_COLUMNS].astype(float)
