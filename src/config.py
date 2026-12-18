"""Where the data lives, and modelling settings.

Historical data sits on the Domino NetApp Volume `Historical_Batch_Viability`,
mounted in workspaces and Jobs at /mnt/netapp-volumes/Historical_Batch_Viability.
Attach that volume when you start the workspace or Job.

Environment variables override the defaults, which is handy for running locally:
    BATCH_HISTORICAL_DIR   folder with historical_batches.csv, historical_batch_records.csv, historical_batch_outcomes.csv
    BATCH_RECENT_DIR       folder with newer batches: batch_records.csv, per-day files (B-xxxx/B-xxxx_dayNN.csv)
                           and, once batches finish, their own batch_outcomes.csv
"""

import os
from pathlib import Path

HISTORICAL_DIR = Path(os.environ.get("BATCH_HISTORICAL_DIR",
                                     "/mnt/netapp-volumes/Historical_Batch_Viability"))
RECENT_DIR = os.environ.get("BATCH_RECENT_DIR")  # optional

HISTORICAL_FILE = "historical_batches.csv"
HISTORICAL_RECORDS_FILE = "historical_batch_records.csv"
HISTORICAL_OUTCOMES_FILE = "historical_batch_outcomes.csv"
RECENT_RECORDS_FILE = "batch_records.csv"
RECENT_OUTCOMES_FILE = "batch_outcomes.csv"

# Modelling settings
SCORING_DAYS = list(range(1, 15))   # each batch is learned from as it looked at the end of every run day
TEST_FRACTION = 0.25                # share of batches held out for the final test
RANDOM_STATE = 42
REGISTERED_MODEL_NAME = "AbA-Batch-Viability-LogReg"   # name in the Model Registry


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Is the NetApp Volume attached to this workspace or Job? "
            "You can also point at another folder with BATCH_HISTORICAL_DIR."
        )
    return path
