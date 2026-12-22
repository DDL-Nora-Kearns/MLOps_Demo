"""Daily batch scoring: rate every running batch's risk of failing QC.

Run as a scheduled Domino Job each day after the new data has landed, with the
Live_Batch_Viability NetApp Volume attached read-write:

    python src/score_batches.py
    python src/score_batches.py --model-version 3     # pin the approved version
    python src/score_batches.py --include-finished    # one-off catch-up, incl. batches that finished

The model is loaded once from the Model Registry, then every running batch is
scored as of each completed run day that doesn't have a score yet (normally just
the newest day; on the first run, or after a new model version, every day so far), using the same code as the endpoint
(src/scoring.py). Results are appended to risk_scores.csv on the live volume,
which the Batch Risk Monitor app reads:

    scored_at, batch_id, as_of_day, risk_of_failure, status, top_drivers,
    raw_material_lot, model_name, model_version

A batch is scored once per run day and model version, so a rerun doesn't add
duplicate rows. Scores are kept for every day, which gives the app each batch's
risk trend and an audit trail of which model produced which score.
"""

import argparse
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scoring  # noqa: E402

DEFAULT_LIVE_DIR = os.environ.get("BATCH_LIVE_DIR", "/mnt/netapp-volumes/Live_Batch_Viability/Antibody_B")
SCORES_FILE = "risk_scores.csv"
COLUMNS = ["scored_at", "batch_id", "as_of_day", "risk_of_failure", "status", "top_drivers",
           "raw_material_lot", "model_name", "model_version"]
PLANT_TZ = ZoneInfo("America/Los_Angeles")


def batches_to_score(live_dir: Path, include_finished: bool) -> pd.DataFrame:
    records = pd.read_csv(live_dir / "batch_records.csv")
    keep = ["running", "complete"] if include_finished else ["running"]
    return records[records["status"].isin(keep)]


def batch_readings(live_dir: Path, batch_id: str) -> pd.DataFrame:
    files = sorted((live_dir / batch_id).glob(f"{batch_id}_day*.csv"))
    return pd.concat((pd.read_csv(f) for f in files), ignore_index=True) if files else pd.DataFrame()


def write_csv(df: pd.DataFrame, path: Path):
    """Write via a temp file and rename, so the app never reads half a file."""
    with tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".tmp", delete=False) as tmp:
        df.to_csv(tmp.name, index=False)
    os.replace(tmp.name, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--live-dir", default=DEFAULT_LIVE_DIR)
    p.add_argument("--model-name", default=scoring.MODEL_NAME,
                   help="registered model name (default: MODEL_NAME, else %(default)s)")
    p.add_argument("--model-version", default=scoring.MODEL_VERSION,
                   help="registered version to use, e.g. 3 (default: MODEL_VERSION, else the latest)")
    p.add_argument("--include-finished", action="store_true",
                   help="also score finished batches for any run days they're missing (one-off catch-up)")
    args = p.parse_args()

    live_dir = Path(args.live_dir)
    if not (live_dir / "batch_records.csv").exists():
        sys.exit(f"{live_dir}/batch_records.csv not found. Is the Live_Batch_Viability volume attached?")

    model, version = scoring.load_model(args.model_name, args.model_version)
    print(f"Scoring with {args.model_name} version {version}")

    scores_path = live_dir / SCORES_FILE
    existing = pd.read_csv(scores_path, dtype={"model_version": str}) if scores_path.exists() \
        else pd.DataFrame(columns=COLUMNS)
    done = set(zip(existing["batch_id"], existing["as_of_day"].astype(int), existing["model_version"].astype(str)))

    scored_at = datetime.now(PLANT_TZ).strftime("%Y-%m-%d %H:%M")
    new_rows, skipped = [], 0
    for _, rec in batches_to_score(live_dir, args.include_finished).iterrows():
        batch_id = rec["batch_id"]
        readings = batch_readings(live_dir, batch_id)
        if readings.empty:
            continue
        latest_day = int(readings["run_day"].max())
        # Score every completed day not yet scored by this model version, not just the latest.
        # Each day uses only the readings up to the end of that day, exactly what was known then,
        # so a batch that started before scoring began still gets its full risk trend.
        for day in range(1, latest_day + 1):
            if (batch_id, day, version) in done:
                skipped += 1
                continue
            r = scoring.score_batch(model, batch_id, readings[readings["run_day"] <= day],
                                    rec["raw_material_lot"])
            new_rows.append({
                "scored_at": scored_at, "batch_id": batch_id, "as_of_day": r["as_of_day"],
                "risk_of_failure": r["risk_of_failure"], "status": r["status"],
                "top_drivers": "; ".join(d["label"] for d in r["top_drivers"]),
                "raw_material_lot": rec["raw_material_lot"],
                "model_name": args.model_name, "model_version": version,
            })
            print(f"  {batch_id} day {r['as_of_day']:>2}: {r['risk_of_failure']:.0%}  {r['status']}")

    if new_rows:
        write_csv(pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)[COLUMNS], scores_path)
    print(f"Wrote {len(new_rows)} new scores ({skipped} batch-days already scored). Log: {scores_path}")


if __name__ == "__main__":
    main()
