# Batch Viability

Predicts whether a production batch is likely to fail final quality testing, using process data collected while the batch is still running. The goal is to give manufacturing engineers an early warning, days before release testing, so they can step in, review the batch, or plan around it.

Everything here runs on Domino: training, experiment tracking, the retraining pipeline, the model endpoint, and the engineer-facing app.

## Background

In a fed-batch process, sensors log temperature, pH, dissolved oxygen, feed rates and other parameters throughout a run. Whether the batch passes is only known at the end, from lab results. By then it's too late to change anything.

This project uses historical batches to learn which early process patterns lead to a failed batch, then scores live batches against that model. The score is decision support for the engineer. It does not replace release testing or the Quality sign-off.

## Process

```mermaid
flowchart TB
    subgraph BUILD["1 · Build and retrain"]
        direction LR
        DATA[("Historical batch data<br/>NetApp Volume snapshot")]
        subgraph FLOW["Flow · each step runs as a Job"]
            direction LR
            TRAIN["train.py<br/>gather batches · features · fit"]
            EVAL["evaluate.py<br/>compare with production"]
            TRAIN --> EVAL
        end
        MLF["MLflow experiment<br/>params · metrics · model"]
        DATA --> TRAIN
        TRAIN -. logs runs .-> MLF
    end

    subgraph GOVERN["2 · Govern"]
        direction LR
        REG{{"Model Registry<br/>versioned · model card"}}
        QA(["Quality approval"])
        REG --> QA
    end

    subgraph DELIVER["3 · Deliver"]
        direction LR
        API["Model Endpoint<br/>features in · risk score out"]
        APP["Batch Risk Monitor<br/>Streamlit app for engineers"]
        API --> APP
    end

    EVAL -- candidate version --> REG
    QA -- approved version only --> API

    classDef data fill:#E8F1FD,stroke:#2F6FD6,stroke-width:2px,color:#14152B
    classDef step fill:#F1ECFF,stroke:#5B32D6,stroke-width:2px,color:#14152B
    classDef track fill:#FFFFFF,stroke:#8C8FA8,stroke-width:1.5px,stroke-dasharray:4 3,color:#14152B
    classDef govern fill:#FFF3E0,stroke:#D9822B,stroke-width:2px,color:#14152B
    classDef deliver fill:#E7F6EE,stroke:#2E9D5B,stroke-width:2px,color:#14152B

    class DATA data
    class TRAIN,EVAL step
    class MLF track
    class REG,QA govern
    class API,APP deliver
    style BUILD fill:#FCFCFE,stroke:#C9C7E0,color:#14152B
    style FLOW fill:#F7F5FD,stroke:#5B32D6,color:#14152B
    style GOVERN fill:#FFFCF7,stroke:#E8C9A0,color:#14152B
    style DELIVER fill:#F7FCF9,stroke:#A9D9BC,color:#14152B
```

## Repository layout

```
.
├── README.md
├── requirements.txt          # minimum package versions, mirrored in the Domino environment
├── data/
│   └── generate_batches.py   # makes the synthetic batch data (see Data)
├── simulator/
│   └── simulate_day.py       # daily Job that writes new live batch data
├── src/
│   ├── config.py             # where the data lives, modelling settings
│   ├── features.py           # feature engineering, shared by training and the endpoint
│   ├── train.py              # gathers batches with known outcomes, trains, logs to MLflow
│   ├── scoring.py            # scoring logic shared by the endpoint and the daily Job
│   ├── score_batches.py      # daily Job: scores every running batch, appends to risk_scores.csv
│   └── evaluate.py           # compares a new model with the production version (to come)
├── flows/
│   └── batch_viability_flow.py   # train -> evaluate pipeline (to come)
├── endpoint/
│   ├── predict.py            # the function the Model Endpoint calls
│   └── example_request*.json # sample requests for testing the endpoint
├── app/
│   └── app.py                # Batch Risk Monitor, Streamlit
└── app.sh                    # starts the App in Domino
```

## Data

The data is **synthetic**. `data/generate_batches.py` simulates a monoclonal antibody made in 14-day fed-batch runs across two sites and five bioreactors. Nothing here comes from a real plant. With the same seed it produces exactly the same data.

It lands in S3 and is copied onto NetApp Volumes. Historical and live data are kept in separate files and folders, and only combined in memory when a model is trained:

```
batch_viability/
├── historical/                         -> Historical_Batch_Viability NetApp Volume
│   ├── historical_batches.csv          hourly process data for 300 finished batches (bulk historian export)
│   ├── historical_batch_records.csv    one row per historical batch: site, bioreactor, raw material lot, start date
│   └── historical_batch_outcomes.csv   one row per historical batch: final titer and viability, failed_qc, failure_reason
└── live/                               running batches (8 of them)
    ├── batch_records.csv               one row per running batch: site, bioreactor, raw material lot, start date
    └── B-2417/                         one folder per running batch
        ├── B-2417_day01.csv            24 hourly rows per completed run day
        └── ...
```

Sensor readings (temperature, pH, dissolved oxygen, agitation, feed) are hourly. Lab measurements (viable cell density, viability, glucose, lactate, titer) come from one sample a day, so they only appear in the 08:00 row.

About 1 in 5 historical batches failed QC. Failures were simulated from a few hidden causes plus noise: dissolved oxygen dips on days 3–4, slow cell growth, late feeds, pH drifting high, and one poor raw material lot (`LOT-118`).

To make the data yourself, or move the running batches on by a day:

```bash
python data/generate_batches.py --out output          # writes output/batch_viability/historical and /live
python data/generate_batches.py --out output --add-day
```

### Live data: the daily simulator

`simulator/simulate_day.py` plays the role of the plant's data historian. It runs once a day as a scheduled Domino Job and writes to the `Live_Batch_Viability` NetApp Volume (`/mnt/netapp-volumes/Live_Batch_Viability/Antibody_B`). Each run:

- writes the hourly file for every run day that has finished since the last run, continuing each batch's own history;
- when a batch completes day 14, adds its QC result to `batch_outcomes.csv` and marks it complete in `batch_records.csv`;
- starts a new batch in the freed bioreactor, so 8 batches are always running.

It works from the plant clock (US Pacific time) and only adds what's missing, so a rerun or a missed day is harmless. Finished batches stay in the folder, and are what retraining picks up with `--recent-dir /mnt/netapp-volumes/Live_Batch_Viability/Antibody_B`.

```bash
python simulator/simulate_day.py                      # bring live batches up to date
python simulator/simulate_day.py --dry-run            # show what would be written
python simulator/simulate_day.py --now "2026-12-25 12:00" --live-dir output/batch_viability/live   # test locally
```

In production, this Job would be replaced by the plant's own systems feeding the volume.

### Label and features

- **Label:** `failed_qc` from `historical_batch_outcomes.csv` (and, when retraining, the live folder's `batch_outcomes.csv`). Outcome columns are never used as features.
- **Scoring days:** each historical batch becomes 14 training rows, one for how it looked at the end of each run day, built only from data recorded up to then. That's what lets the app show a batch's risk every day of the run. Train and test sets are split by batch, so no batch appears on both sides.
- **Features** (all in `src/features.py`):
  - Dissolved oxygen: mean, minimum, hours below 25%, and hours below 25% on days 3–4.
  - pH: mean, maximum and trend per day. Temperature: mean and variability. Agitation: mean.
  - Feeds: count, and total hours late against the 08:00 schedule.
  - Latest lab results: cell density, viability, glucose, lactate and titer. Cell density growth rate, and drop in viability from its peak.
  - Cell density and titer compared with a reference ("golden batch") profile for that run day.
  - Raw material lot, one-hot encoded.

The same `build_features()` function is used for training and for live scoring, so a batch is described identically in both.

### First training and retraining

There is one training script for both. Each run gathers every batch with a known QC outcome, builds features and trains from scratch:

- **First training:** the 300 batches in `historical_batches.csv`.
- **Retraining:** the same, plus newer batches from the live folder (`--recent-dir`) that have since finished. Their details come from that folder's `batch_records.csv`, and their QC results from a `batch_outcomes.csv` in the same folder, so history and newer batches never share a file.

Using the same code both times means a retrained model can be compared fairly with the one in production. Each run logs how many historical and recent batches it used and a fingerprint of the training data, and is tagged `initial` or `retrain`.

## Getting started

1. **Environment.** Use the project's Domino environment: a Domino standard base image with the packages in `requirements.txt` added. If you change a package, update both so workspaces and Jobs stay identical.
2. **Data.** Attach the `Historical_Batch_Viability` NetApp Volume when you start the workspace or Job. `train.py` reads `historical_batches.csv`, `historical_batch_records.csv` and `historical_batch_outcomes.csv` from `/mnt/netapp-volumes/Historical_Batch_Viability`. To read from somewhere else, set `BATCH_HISTORICAL_DIR`.
3. **Explore in a workspace.** Start a JupyterLab or VS Code workspace on the project. A standard CPU hardware tier is plenty.
4. **Train as a Job.** In Jobs, click Run, attach the volume, and use one of these as the command. Run each once so you can compare them in Experiments.
   ```bash
   python src/train.py --model logreg          # baseline
   python src/train.py --model random_forest
   python src/train.py --model xgboost
   ```
5. **Register the winner.** Rerun the best model with `--register` to add a new version of `AbA-Batch-Viability-LogReg` to the Model Registry.
   ```bash
   python src/train.py --model xgboost --register
   ```
6. **Retrain later.** Add newer batches with `--recent-dir` (or set `BATCH_RECENT_DIR`):
   ```bash
   python src/train.py --model xgboost --recent-dir /mnt/netapp-volumes/<recent-batches-volume>
   ```

## Experiment tracking

`train.py` logs each run to the experiment `batch-viability-<your username>`. It records:
- **Parameters:** the model type, the risk threshold, and only the settings that model uses (`C` for logistic regression; trees, depth and learning rate for the tree models).
- **Metrics on held-out batches** (`test_` prefix): ROC AUC, PR AUC, recall, precision and F1 on failed batches, accuracy, and Brier score (how well calibrated the risk is).
- **The same metrics on day 5 only** (`day5_` prefix), the last score before the day-6 decision point.
- **Cross-validated ROC AUC** on the training batches (`cv_roc_auc`).
- **ROC AUC and recall by run day** (`roc_auc_by_day`, `recall_failed_by_day`), which show as line charts of how early the model catches a bad batch.
- **Artifacts:** feature importances, a confusion matrix, and the fitted model with its input schema.

Compare runs in the project's Experiments view.

We care most about **recall on failing batches**: missing a bad batch costs far more than an extra review of a good one. Day 5 matters most because it's the last score before the day-6 decision point.

## Retraining and promotion

The Flow in `flows/batch_viability_flow.py` runs prepare, train and evaluate on a schedule as new batch data arrives. It produces a **candidate** model and compares it with the version in production.

**A retrained model never goes to production automatically.** Promotion goes through the Model Registry:

1. Register the candidate as a new version, with an updated model card: purpose, training data snapshot, metrics and known limits.
2. Quality reviews and approves it.
3. Only then is the endpoint moved to the new version.

The endpoint always serves one approved version, and every score records which version produced it.

## Daily scoring

`src/score_batches.py` runs as a scheduled Domino Job every day after the simulator, with the `Live_Batch_Viability` volume attached read-write. It loads the approved model from the Model Registry once, scores every running batch as of its latest completed run day, and appends the results to `risk_scores.csv` on the live volume:

| Column | Meaning |
|---|---|
| `scored_at` | When the score was made (US Pacific time) |
| `batch_id`, `as_of_day` | Which batch, and the run day it was scored on |
| `risk_of_failure`, `status` | Risk of failing QC, and High risk / Watch / On track |
| `top_drivers` | The main reasons behind the score |
| `raw_material_lot` | The batch's raw material lot |
| `model_name`, `model_version` | Exactly which registered model produced the score |

```bash
python src/score_batches.py                       # uses MODEL_VERSION, or the latest version
python src/score_batches.py --model-version 3     # pin the approved version
```

A batch is scored once per run day and model version, so reruns don't duplicate rows. Keeping every day's score gives the app each batch's risk trend, plus an audit trail of which model scored what.

Batch scoring (this Job) and on-demand scoring (the endpoint) both use `src/scoring.py`, so a batch gets the same risk, status and drivers either way.

## Model endpoint

`endpoint/predict.py` is the scoring function behind the Domino endpoint (file `endpoint/predict.py`, function `predict`). When the endpoint starts, it loads the registered model `AbA-Batch-Viability-LogReg` from the Model Registry. Set `MODEL_VERSION` on the endpoint to pin the version Quality approved. Each request builds features with the same `build_features()` used in training, so a batch is described identically in both.

Send a running batch's hourly readings (see `endpoint/example_request.json`):

```json
{"data": {"batch_id": "B-2417", "raw_material_lot": "LOT-121",
          "readings": {"run_day": [1, 1, ...], "hour": [0, 1, ...], "dissolved_oxygen_pct": [40.1, 39.6, ...], ...}}}
```

Or, if the endpoint can see the live batch folder (`BATCH_LIVE_DIR`), just the batch ID:

```json
{"data": {"batch_id": "B-2417"}}
```

Response:

```json
{
  "batch_id": "B-2417",
  "as_of_day": 5,
  "risk_of_failure": 0.974,
  "status": "High risk",
  "top_drivers": [
    {"feature": "feed_delay_hours", "label": "Hours of feed delay (higher than usual)", "value": 2.0, "contribution": 1.528},
    {"feature": "do_mean", "label": "Average dissolved oxygen (lower than usual)", "value": 36.044, "contribution": 1.16},
    ...
  ],
  "model_name": "AbA-Batch-Viability-LogReg",
  "model_version": "1"
}
```

Status bands: **High risk** at 60% and above, **Watch** from 30%, **On track** below that. Drivers are the features pushing this batch's risk up the most, compared with the training batches.

## Batch Risk Monitor app

`app/app.py` is a Streamlit app for manufacturing engineers, published as a Domino App (`app.sh` starts it on port 8888). It reads what the daily Jobs write to the live volume, and refreshes every minute or on **Refresh data**:

- **Summary:** batches running, how many are High risk or Watch, and how many are awaiting their first score.
- **Running batches:** each batch's latest risk, status, run day, top driver and bioreactor, riskiest first.
- **Selected batch:** its risk by run day against the 60% alert line, what's driving the score, and which model version scored it.
- **Process data:** the selected batch's temperature, pH, dissolved oxygen, cell density, viability, titer, glucose, lactate and agitation over the run, against the typical healthy range or the golden batch.
- **Recently finished batches:** what the model predicted on day 5 against the actual QC result.

Attach the `Live_Batch_Viability` volume to the App (read-only is enough). To add a **Re-score now** button that calls the model endpoint for the selected batch, set `ENDPOINT_URL` and `ENDPOINT_TOKEN` on the App.

```bash
BATCH_LIVE_DIR=output/batch_viability/live streamlit run app/app.py    # run locally
```

## Limitations

- The data is synthetic, and its failure causes were designed in. The pipeline carries over to real batch records, but the features, model and thresholds would need to be rebuilt and validated on them.
- The model is only as good as the process data behind it. A new raw material lot, equipment change or recipe change can shift the data, and the model should be re-evaluated before its scores are trusted.
- Risk thresholds in the app (Watch, High risk) are set for demonstration and should be agreed with the process and Quality teams before real use.

## Contact

Nora Kearns, maintainer. Questions and issues are welcome in the repo.
