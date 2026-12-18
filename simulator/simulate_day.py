"""Plays the role of the plant's data historian for the demo.

Run once a day as a scheduled Domino Job, with the Live_Batch_Viability NetApp
Volume attached read-write:

    python simulator/simulate_day.py

Each run brings the live batches up to date with the calendar:
  - writes the hourly file for every run day that has finished since the last run
    (B-2417/B-2417_day06.csv, ...), continuing each batch's own history;
  - when a batch completes day 14, writes its QC result to batch_outcomes.csv and
    marks it complete in batch_records.csv;
  - starts a new batch in the freed bioreactor, so 8 batches are always running.

It only ever adds what's missing, so a rerun or a missed day is harmless. All data
is synthetic. Batch details and outcomes follow the same hidden factors as
data/generate_batches.py.

Options:
    --live-dir   folder holding batch_records.csv and the batch folders
                 (default: /mnt/netapp-volumes/Live_Batch_Viability/Antibody_B)
    --now        pretend it's this time, e.g. "2026-12-20 12:00" (for testing)
    --dry-run    show what would be written without writing anything
"""

import argparse
import os
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import generate_batches as gen  # noqa: E402  (same simulation as the historical data)

DEFAULT_LIVE_DIR = os.environ.get("BATCH_LIVE_DIR", "/mnt/netapp-volumes/Live_Batch_Viability/Antibody_B")
SEED = 7
PLANT_TZ = ZoneInfo("America/Los_Angeles")  # the plant clock; Domino Jobs may run in UTC
RUNNING_TARGET = 8
OUTCOME_COLUMNS = ["batch_id", "final_titer_g_l", "final_viability_pct", "failed_qc", "failure_reason"]

ORIGINAL_LIVE = {b: f for b, _, f in gen.LIVE_BATCHES}


# ---------------------------------------------------------------------------
# Each batch's full 14-day history, rebuilt the same way every time
# ---------------------------------------------------------------------------

def batch_history(rec: pd.Series) -> tuple[pd.DataFrame, dict]:
    """The batch's complete simulated run and its hidden factors (deterministic per batch)."""
    batch_id = rec["batch_id"]
    rng = np.random.default_rng(gen.batch_seed(SEED, batch_id))
    rng.integers(len(_site_reactors()))  # same draw order as when the batch was created
    if batch_id in ORIGINAL_LIVE:
        f = gen.complete_factors(ORIGINAL_LIVE[batch_id])
    else:
        rng.random()                    # lot draw
        rng.integers(len(gen.LOTS))     # lot draw
        f = gen.draw_factors(rng)
    f["lot"] = rec["raw_material_lot"]
    start = datetime.fromisoformat(str(rec["start_date"]))
    return gen.simulate_batch(batch_id, start, f, rng), f


def new_batch_record(batch_id: str, start: datetime, site: str, reactor: str) -> dict:
    rng = np.random.default_rng(gen.batch_seed(SEED, batch_id))
    rng.integers(len(_site_reactors()))
    lot = gen.LOTS[-1] if rng.random() > 0.2 else gen.LOTS[int(rng.integers(len(gen.LOTS)))]
    return {"batch_id": batch_id, "product": gen.PRODUCT, "site": site, "bioreactor_id": reactor,
            "raw_material_lot": lot, "start_date": start.date().isoformat(), "status": "running"}


def outcome_for(batch_id: str, df: pd.DataFrame, f: dict) -> dict:
    rng = np.random.default_rng(gen.batch_seed(SEED, batch_id) + 1)
    failed, reason = gen.draw_outcome(f, rng)
    return {"batch_id": batch_id,
            "final_titer_g_l": float(df["titer_g_l"].dropna().iloc[-1]),
            "final_viability_pct": float(df["viability_pct"].dropna().iloc[-1]),
            "failed_qc": failed, "failure_reason": reason}


def _site_reactors():
    return [(s, r) for s, rs in gen.SITES.items() for r in rs]


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def write_csv(df: pd.DataFrame, path: Path, dry_run: bool):
    """Write via a temp file and rename, so readers never see half a file."""
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".tmp", delete=False) as tmp:
        df.to_csv(tmp.name, index=False)
    os.replace(tmp.name, path)


def days_written(live_dir: Path, batch_id: str) -> int:
    return len(list((live_dir / batch_id).glob(f"{batch_id}_day*.csv")))


def completed_days(start: datetime, now: datetime) -> int:
    """Run days fully finished by `now` (a batch starts at midnight on its start date)."""
    return max(0, min(gen.RUN_DAYS, int((now - start).total_seconds() // 86400)))


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def run(live_dir: Path, now: datetime, dry_run=False):
    records_path = live_dir / "batch_records.csv"
    outcomes_path = live_dir / "batch_outcomes.csv"
    records = pd.read_csv(records_path)
    outcomes = pd.read_csv(outcomes_path) if outcomes_path.exists() else pd.DataFrame(columns=OUTCOME_COLUMNS)
    log = []

    # Loop so that, when catching up several days, a batch started mid-way also gets its days
    while True:
        changed = False
        for i, rec in records[records["status"] == "running"].iterrows():
            batch_id = rec["batch_id"]
            start = datetime.fromisoformat(str(rec["start_date"]))
            have, due = days_written(live_dir, batch_id), completed_days(start, now)
            if due <= have:
                continue
            history, f = batch_history(rec)
            for day in range(have + 1, due + 1):
                write_csv(history[history["run_day"] == day], live_dir / batch_id / f"{batch_id}_day{day:02d}.csv", dry_run)
                log.append(f"{batch_id}: wrote day {day:02d}")
            if due == gen.RUN_DAYS:
                result = outcome_for(batch_id, history, f)
                outcomes = pd.concat([outcomes[outcomes["batch_id"] != batch_id], pd.DataFrame([result])],
                                     ignore_index=True)
                records.loc[i, "status"] = "complete"
                log.append(f"{batch_id}: finished, QC {'FAILED' if result['failed_qc'] else 'passed'}")
                # Start the next batch in the same bioreactor, on the day this one finished
                next_num = max(int(b.split("-")[1]) for b in records["batch_id"]) + 1
                new = new_batch_record(f"B-{next_num}", start + timedelta(days=gen.RUN_DAYS),
                                       rec["site"], rec["bioreactor_id"])
                records = pd.concat([records, pd.DataFrame([new])], ignore_index=True)
                log.append(f"{new['batch_id']}: started in {new['bioreactor_id']} on {new['start_date']}")
            changed = True
        if not changed:
            break

    if log:
        write_csv(records, records_path, dry_run)
        write_csv(outcomes[OUTCOME_COLUMNS], outcomes_path, dry_run)
    running = int((records["status"] == "running").sum())
    return log, running


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--live-dir", default=DEFAULT_LIVE_DIR)
    p.add_argument("--now", default=None, help='e.g. "2026-12-20 12:00"; defaults to the current time')
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    live_dir = Path(args.live_dir)
    if not (live_dir / "batch_records.csv").exists():
        sys.exit(f"{live_dir}/batch_records.csv not found. Is the Live_Batch_Viability volume attached (read-write)?")
    now = datetime.fromisoformat(args.now) if args.now else datetime.now(PLANT_TZ).replace(tzinfo=None)

    log, running = run(live_dir, now, args.dry_run)
    print(f"Simulated up to {now:%Y-%m-%d %H:%M} in {live_dir}{' (dry run)' if args.dry_run else ''}")
    print("\n".join(log) if log else "Nothing new: every finished run day is already written.")
    print(f"Batches running: {running}")
    if running != RUNNING_TARGET:
        print(f"Note: expected {RUNNING_TARGET} running batches.")


if __name__ == "__main__":
    main()
