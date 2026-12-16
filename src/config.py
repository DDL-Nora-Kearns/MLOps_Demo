"""Where the data lives, and modelling settings.

Historical data sits on the Domino NetApp Volume `Historical_Batch_Viability`,
mounted in workspaces and Jobs at /mnt/netapp-volumes/Historical_Batch_Viability.
Attach that volume when you start the workspace or Job.

Environment variables override the defaults, which is handy for running locally:
    BATCH_HISTORICAL_DIR   folder with historical_batches.csv, batch_records.csv, batch_outcomes.csv
    BATCH_RECENT_DIR       folder with per-day files for newer batches (B-xxxx/B-xxxx_dayNN.csv)
"""

import os
from pathlib import Path

HISTORICAL_DIR = Path(os.environ.get("BATCH_HISTORICAL_DIR",
                                     "/mnt/netapp-volumes/Historical_Batch_Viability"))
RECENT_DIR = os.environ.get("BATCH_RECENT_DIR")  # optional

HISTORICAL_FILE = "historical_batches.csv"
RECORDS_FILE = "batch_records.csv"
OUTCOMES_FILE = "batch_outcomes.csv"

# Modelling settings
SCORING_DAYS = list(range(1, 15))   # each batch is learned from as it looked at the end of every run day
TEST_FRACTION = 0.25                # share of batches held out for the final test
RANDOM_STATE = 42
REGISTERED_MODEL_NAME = "batch-viability"


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Is the NetApp Volume attached to this workspace or Job? "
            "You can also point at another folder with BATCH_HISTORICAL_DIR."
        )
    return path
