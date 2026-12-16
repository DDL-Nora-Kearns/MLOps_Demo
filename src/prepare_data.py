"""Build the training table from the historical batches.

Reads the raw files from the NetApp Volume and writes
processed/training_features.parquet: one row per batch per scoring day
(each batch as it looked on day 2, day 3, ... day 10), with the label.

    python src/prepare_data.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import features  # noqa: E402


def main():
    data = config.data_dir()
    print(f"Reading batch data from {data}")

    process = features.load_historical(data)
    records = features.load_records(data)
    outcomes = features.load_outcomes(data).set_index("batch_id")

    tables = []
    for day in config.SCORING_DAYS:
        f = features.build_features(process, records, as_of_day=day)
        tables.append(f)
    table = pd.concat(tables)
    table = table.join(outcomes[["failed_qc"]], how="inner")

    out = config.features_dir() / "training_features.parquet"
    table.reset_index().to_parquet(out, index=False)

    summary = {
        "source": str(data),
        "batches": int(table.index.nunique()),
        "rows": int(len(table)),
        "scoring_days": config.SCORING_DAYS,
        "failure_rate": round(float(outcomes["failed_qc"].mean()), 3),
    }
    (config.features_dir() / "training_features_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
