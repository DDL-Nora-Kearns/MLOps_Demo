"""Generate synthetic bioreactor batch data for the Batch Viability demo.

All data here is simulated. It's shaped like what a plant data historian and a
lab system would export for a monoclonal antibody made in 14-day fed-batch runs.

Output layout (ready to upload to S3 as-is):

    batch_viability/
    ├── historical/                         -> Historical_Batch_Viability NetApp Volume
    │   ├── historical_batches.csv          hourly process data for every historical batch (bulk historian export)
    │   ├── historical_batch_records.csv    one row per historical batch: site, bioreactor, lot, start date
    │   └── historical_batch_outcomes.csv   one row per historical batch: final titer, pass/fail, failure reason
    └── live/                               running batches, kept separate from history
        ├── batch_records.csv               one row per running batch: site, bioreactor, lot, start date
        └── B-2417/                         one folder per running batch, one file per completed run day
            ├── B-2417_day01.csv            24 hourly rows
            └── ...

Usage:
    python data/generate_batches.py                 # build everything from scratch
    python data/generate_batches.py --add-day       # live batches advance one run day
    python data/generate_batches.py --out some/dir --n-historical 300 --seed 7

Failures are driven by a handful of hidden factors (dissolved oxygen dips on
days 3-4, slow cell growth, late feeds, pH drifting high, and one poor raw
material lot) plus noise, so a model trained on early-run data can learn the
pattern but not perfectly.
"""

import argparse
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PRODUCT = "mAb-01"
RUN_DAYS = 14
HOURS = 24
SAMPLE_HOUR = 8          # daily lab sample (cell density, viability, metabolites, titer)
FEED_HOUR = 8            # daily feed bolus, from day 3
BIOREACTOR_VOLUME_L = 2000
SITES = {"Site 1": ["BR-01", "BR-02", "BR-03"], "Site 2": ["BR-11", "BR-12"]}
LOTS = ["LOT-104", "LOT-109", "LOT-112", "LOT-115", "LOT-118", "LOT-121"]
BAD_LOT = "LOT-118"      # the quietly worse raw material lot
TODAY = datetime(2026, 12, 16)

# The 8 live batches shown in the Batch Risk Monitor, with the day each has reached
# and the hidden factors that make their risk scores tell the dashboard's story.
LIVE_BATCHES = [
    # batch_id, current run day, factors
    ("B-2408", 12, {}),
    ("B-2409", 7, {"growth": 0.55}),
    ("B-2412", 4, {"lot": BAD_LOT}),
    ("B-2415", 9, {"ph_drift": 0.035}),
    ("B-2417", 5, {"do_dip": 0.75, "growth": 0.72, "feed_delay_h": 2, "feed_delay_day": 4}),
    ("B-2419", 2, {}),
    ("B-2420", 1, {}),
    ("B-2421", 3, {"feed_delay_h": 3, "feed_delay_day": 3}),
]

PROCESS_COLUMNS = [
    "timestamp", "batch_id", "run_day", "hour",
    "temperature_c", "ph", "dissolved_oxygen_pct", "agitation_rpm", "feed_volume_l",
    "viable_cell_density_e6_ml", "viability_pct", "glucose_g_l", "lactate_g_l", "titer_g_l",
]


# ---------------------------------------------------------------------------
# Hidden batch factors and outcome
# ---------------------------------------------------------------------------

def draw_factors(rng):
    """Random hidden factors for a historical batch."""
    f = {
        "do_dip": rng.uniform(0.4, 0.9) if rng.random() < 0.18 else 0.0,
        "growth": float(np.clip(rng.normal(1.0, 0.12), 0.5, 1.25)),
        "feed_delay_h": int(rng.choice([1, 2, 3, 4])) if rng.random() < 0.15 else 0,
        "feed_delay_day": int(rng.integers(3, 7)),
        "ph_drift": rng.uniform(0.02, 0.045) if rng.random() < 0.12 else 0.0,
        "lot": None,  # set from the lot drawn in the batch record
    }
    return f


def complete_factors(f):
    """Fill defaults for a hand-specified (live) batch."""
    base = {"do_dip": 0.0, "growth": 1.0, "feed_delay_h": 0, "feed_delay_day": 4,
            "ph_drift": 0.0, "lot": None}
    base.update(f)
    return base


def risk_contributions(f):
    """Log-odds contribution of each factor to failing QC."""
    return {
        "Dissolved oxygen excursion": 3.2 * f["do_dip"],
        "Low cell growth": 6.0 * max(0.0, 0.95 - f["growth"]),
        "Late feed": 0.45 * f["feed_delay_h"],
        "pH drift": 45.0 * f["ph_drift"],
        "Raw material lot": 1.3 if f["lot"] == BAD_LOT else 0.0,
    }


def draw_outcome(f, rng):
    contrib = risk_contributions(f)
    score = -2.1 + sum(contrib.values()) + rng.normal(0, 0.9)
    failed = score > 0
    if failed:
        driver = max(contrib, key=contrib.get)
        reason = {
            "Dissolved oxygen excursion": "Low viability at harvest",
            "Low cell growth": "Titer below specification",
            "Late feed": "Titer below specification",
            "pH drift": "Product quality attribute out of specification",
            "Raw material lot": "Product quality attribute out of specification",
        }[driver] if contrib[driver] > 0.3 else "Titer below specification"
    else:
        reason = ""
    return int(failed), reason


# ---------------------------------------------------------------------------
# Hourly process data for one batch
# ---------------------------------------------------------------------------

def simulate_batch(batch_id, start, f, rng):
    """Return a DataFrame of 14 x 24 hourly rows for one batch."""
    rows = []
    t_hours = np.arange(RUN_DAYS * HOURS)
    lot_penalty = 0.9 if f["lot"] == BAD_LOT else 1.0

    # Daily lab values (taken at SAMPLE_HOUR), from a simple growth curve
    days = np.arange(1, RUN_DAYS + 1)
    peak = 18.0 * f["growth"] * lot_penalty
    vcd = peak / (1 + np.exp(-(days - 5.0) / 1.2))
    decline_start = 9 - 2.5 * f["do_dip"]
    vcd = vcd * np.where(days > decline_start, np.exp(-0.06 * (days - decline_start)), 1.0)
    vcd = vcd * rng.normal(1, 0.04, RUN_DAYS)

    viability = 98.5 - np.where(days > decline_start, (days - decline_start) * (2.0 + 4.0 * f["do_dip"]), 0)
    viability -= 8.0 * f["do_dip"] * ((days >= 4) & (days <= 6))
    viability = np.clip(viability + rng.normal(0, 0.6, RUN_DAYS), 55, 99.5)

    cumulative_cells = np.cumsum(vcd)
    titer = 0.028 * cumulative_cells * lot_penalty * (1 - 0.06 * f["feed_delay_h"] / 4)
    titer = np.maximum(titer + rng.normal(0, 0.03, RUN_DAYS), 0.0)

    glucose = np.clip(6.0 - 0.22 * vcd + np.where(days >= 3, 1.2, 0) + rng.normal(0, 0.25, RUN_DAYS), 0.4, 8)
    if f["feed_delay_h"]:
        glucose[f["feed_delay_day"] - 1:] -= 0.12 * f["feed_delay_h"]
    glucose = np.clip(glucose, 0.3, 8)
    lactate = np.clip(0.4 + 0.35 * days - 0.03 * days ** 2 + 0.6 * f["do_dip"] * (days >= 3)
                      + rng.normal(0, 0.12, RUN_DAYS), 0.1, 6)

    for h in t_hours:
        day = h // HOURS + 1
        hour = h % HOURS
        d_idx = day - 1

        temperature = 36.9 + rng.normal(0, 0.05)
        ph = 7.00 + rng.normal(0, 0.015)
        if f["ph_drift"] and day >= 3:
            ph += f["ph_drift"] * (day - 2 + hour / 24)

        do = 40.0 + rng.normal(0, 1.5)
        if f["do_dip"] and day in (3, 4) and rng.random() < 0.5:
            do -= 15 + 20 * f["do_dip"] * rng.random()
        do = max(do, 4.0)

        agitation = 110 + 1.6 * vcd[d_idx] + rng.normal(0, 1.0)

        feed = 0.0
        if day >= 3:
            feed_hour = FEED_HOUR + (f["feed_delay_h"] if day == f["feed_delay_day"] else 0)
            if hour == feed_hour:
                feed = round(0.03 * BIOREACTOR_VOLUME_L * rng.normal(1, 0.03), 1)

        sample = hour == SAMPLE_HOUR
        rows.append({
            "timestamp": (start + timedelta(hours=int(h))).strftime("%Y-%m-%d %H:%M"),
            "batch_id": batch_id,
            "run_day": int(day),
            "hour": int(hour),
            "temperature_c": round(temperature, 2),
            "ph": round(ph, 3),
            "dissolved_oxygen_pct": round(do, 1),
            "agitation_rpm": round(agitation, 0),
            "feed_volume_l": feed,
            "viable_cell_density_e6_ml": round(vcd[d_idx], 2) if sample else None,
            "viability_pct": round(viability[d_idx], 1) if sample else None,
            "glucose_g_l": round(glucose[d_idx], 2) if sample else None,
            "lactate_g_l": round(lactate[d_idx], 2) if sample else None,
            "titer_g_l": round(titer[d_idx], 2) if sample else None,
        })
    return pd.DataFrame(rows, columns=PROCESS_COLUMNS)


# ---------------------------------------------------------------------------
# Build everything
# ---------------------------------------------------------------------------

def batch_seed(seed, batch_id):
    """A stable per-batch seed, so a batch's data never changes between runs."""
    return seed * 100_003 + int(batch_id.split("-")[1])


def build(out, n_historical, seed):
    rng = np.random.default_rng(seed)
    root = Path(out) / "batch_viability"
    if root.exists():
        shutil.rmtree(root)
    hist_dir, live_dir = root / "historical", root / "live"
    hist_dir.mkdir(parents=True)
    live_dir.mkdir(parents=True)

    hist_records, live_records, outcomes, history = [], [], [], []
    site_reactors = [(s, r) for s, rs in SITES.items() for r in rs]

    # Historical batches: B-(2408 - n) ... B-2407, started every ~3 days up to Dec 1
    first_num = 2408 - n_historical
    last_start = TODAY - timedelta(days=15)
    for i in range(n_historical):
        num = first_num + i
        batch_id = f"B-{num}"
        brng = np.random.default_rng(batch_seed(seed, batch_id))
        start = (last_start - timedelta(days=3 * (n_historical - 1 - i))).replace(hour=0)
        site, reactor = site_reactors[int(brng.integers(len(site_reactors)))]
        lot = LOTS[min(int(i / n_historical * len(LOTS)), len(LOTS) - 1)] if brng.random() > 0.25 \
            else LOTS[int(brng.integers(len(LOTS)))]
        f = draw_factors(brng)
        f["lot"] = lot
        failed, reason = draw_outcome(f, brng)
        df = simulate_batch(batch_id, start, f, brng)
        history.append(df)
        hist_records.append({"batch_id": batch_id, "product": PRODUCT, "site": site, "bioreactor_id": reactor,
                             "raw_material_lot": lot, "start_date": start.date().isoformat(), "status": "complete"})
        outcomes.append({"batch_id": batch_id,
                         "final_titer_g_l": float(df["titer_g_l"].dropna().iloc[-1]),
                         "final_viability_pct": float(df["viability_pct"].dropna().iloc[-1]),
                         "failed_qc": failed, "failure_reason": reason})

    # Live batches
    for batch_id, current_day, factors in LIVE_BATCHES:
        brng = np.random.default_rng(batch_seed(seed, batch_id))
        f = complete_factors(factors)
        f["lot"] = f["lot"] or LOTS[-1]
        site, reactor = site_reactors[int(brng.integers(len(site_reactors)))]
        start = TODAY - timedelta(days=current_day)
        live_records.append({"batch_id": batch_id, "product": PRODUCT, "site": site, "bioreactor_id": reactor,
                             "raw_material_lot": f["lot"], "start_date": start.date().isoformat(), "status": "running"})
        df = simulate_batch(batch_id, start, f, brng)
        write_live_days(live_dir, batch_id, df, current_day)

    pd.DataFrame(hist_records).to_csv(hist_dir / "historical_batch_records.csv", index=False)
    pd.DataFrame(outcomes).to_csv(hist_dir / "historical_batch_outcomes.csv", index=False)
    pd.concat(history).to_csv(hist_dir / "historical_batches.csv", index=False)
    pd.DataFrame(live_records).to_csv(live_dir / "batch_records.csv", index=False)
    return root


def write_live_days(root, batch_id, df, up_to_day, from_day=1):
    folder = root / batch_id
    folder.mkdir(exist_ok=True)
    for day in range(from_day, up_to_day + 1):
        df[df["run_day"] == day].to_csv(folder / f"{batch_id}_day{day:02d}.csv", index=False)


def add_day(out, seed):
    """Advance every running batch by one run day (writes one new file each)."""
    root = Path(out) / "batch_viability" / "live"
    records = pd.read_csv(root / "batch_records.csv")
    factors_by_id = {b: f for b, _, f in LIVE_BATCHES}
    added = []
    for _, rec in records[records["status"] == "running"].iterrows():
        batch_id = rec["batch_id"]
        done = len(list((root / batch_id).glob(f"{batch_id}_day*.csv")))
        if done >= RUN_DAYS:
            continue
        brng = np.random.default_rng(batch_seed(seed, batch_id))
        f = complete_factors(factors_by_id.get(batch_id, {}))
        f["lot"] = rec["raw_material_lot"]
        brng.integers(5)  # keep the random stream aligned with build()
        start = datetime.fromisoformat(rec["start_date"])
        df = simulate_batch(batch_id, start, f, brng)
        write_live_days(root, batch_id, df, done + 1, from_day=done + 1)
        added.append(f"{batch_id}_day{done + 1:02d}.csv")
    return added


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="output", help="folder to write batch_viability/ into")
    p.add_argument("--n-historical", type=int, default=300, help="number of finished historical batches")
    p.add_argument("--seed", type=int, default=7, help="random seed (same seed, same data)")
    p.add_argument("--add-day", action="store_true", help="advance live batches by one run day")
    args = p.parse_args()

    if args.add_day:
        added = add_day(args.out, args.seed)
        print("Added:", ", ".join(added) if added else "nothing (all live batches finished)")
    else:
        root = build(args.out, args.n_historical, args.seed)
        print(f"Wrote {root}")


if __name__ == "__main__":
    main()
