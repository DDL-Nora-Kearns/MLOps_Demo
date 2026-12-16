"""Paths and settings shared by every step.

The batch data lives on a Domino NetApp Volume. Domino mounts it at
/mnt/netapp-volumes/<volume> in Git-based projects and at
/domino/netapp-volumes/<volume> in DFS projects. We check both, and
BATCH_DATA_DIR overrides everything (handy for running locally).
"""

import os
from pathlib import Path

VOLUME_NAME = os.environ.get("BATCH_VOLUME_NAME", "batch-viability-data")
DATA_FOLDER = "batch_viability"  # the folder copied from S3

_CANDIDATES = [
    Path("/mnt/netapp-volumes") / VOLUME_NAME / DATA_FOLDER,
    Path("/domino/netapp-volumes") / VOLUME_NAME / DATA_FOLDER,
    Path("output") / DATA_FOLDER,  # local run of data/generate_batches.py
]


def data_dir() -> Path:
    """Folder holding batch_records.csv, batch_outcomes.csv, historical_batches.csv and the live batch folders."""
    override = os.environ.get("BATCH_DATA_DIR")
    if override:
        return Path(override)
    for path in _CANDIDATES:
        if (path / "batch_records.csv").exists():
            return path
    raise FileNotFoundError(
        "Couldn't find the batch data. Attach the NetApp Volume "
        f"'{VOLUME_NAME}' to this workspace or job, or set BATCH_DATA_DIR. Looked in: "
        + ", ".join(str(p) for p in _CANDIDATES)
    )


def features_dir() -> Path:
    """Where prepared feature tables are written: next to the raw data, in processed/."""
    override = os.environ.get("BATCH_FEATURES_DIR")
    path = Path(override) if override else data_dir().parent / "processed"
    path.mkdir(parents=True, exist_ok=True)
    return path


# Modelling settings
SCORING_DAYS = list(range(1, 15))   # train on snapshots of each batch as of every run day
TEST_FRACTION = 0.25                # share of batches held out for the final test
RANDOM_STATE = 42
REGISTERED_MODEL_NAME = "batch-viability"
