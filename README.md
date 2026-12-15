# Batch Viability

Predicts whether a production batch is likely to fail final quality testing, using process data collected while the batch is still running. The goal is to give manufacturing engineers an early warning, days before release testing, so they can step in, review the batch, or plan around it.

Everything here runs on Domino: training, experiment tracking, the retraining pipeline, the model endpoint, and the engineer-facing app.

## Background

In a fed-batch process, sensors log temperature, pH, dissolved oxygen, feed rates and other parameters throughout a run. Whether the batch passes is only known at the end, from lab results. By then it's too late to change anything.

This project uses historical batches to learn which early process patterns lead to a failed batch, then scores live batches against that model. The score is decision support for the engineer. It does not replace release testing or the Quality sign-off.

## How it fits together

```mermaid
flowchart TB
    subgraph BUILD["1 · Build and retrain"]
        direction LR
        DATA[("Historical batch data<br/>Domino Dataset snapshot")]
        subgraph FLOW["Flow · each step runs as a Job"]
            direction LR
            PREP["prepare_data.py<br/>early-run features"]
            TRAIN["train.py<br/>fit the model"]
            EVAL["evaluate.py<br/>compare with production"]
            PREP --> TRAIN --> EVAL
        end
        MLF["MLflow experiment<br/>params · metrics · model"]
        DATA --> PREP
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
    class PREP,TRAIN,EVAL step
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
├── requirements.txt          # pinned package versions, mirrored in the Domino environment
├── notebooks/
│   └── 01_eda.ipynb          # exploration: process traces for passing vs failing batches
├── src/
│   ├── prepare_data.py       # raw batch files -> one row per batch of early-run features
│   ├── train.py              # trains a model and logs everything to MLflow
│   └── evaluate.py           # compares the new model with the current production version
├── flows/
│   └── batch_viability_flow.py   # prepare -> train -> evaluate pipeline
├── endpoint/
│   └── predict.py            # the function the Model Endpoint calls
└── app/
    └── app.py                # Batch Risk Monitor (Streamlit)
```

## Data

We use **IndPenSim**, a public simulation of a 100,000 L industrial penicillin fed-batch fermentation. It contains 100 batches with full process and Raman spectroscopy measurements. Batches 91 to 100 include process faults.

- Source: Mendeley Data, https://data.mendeley.com/datasets/pdnjz7zz5x
- Simulator and background: www.industrialpenicillinsimulation.com
- References: Goldrick et al. (2015), *Journal of Biotechnology* 193:70–82; Goldrick et al. (2019), *Computers & Chemical Engineering* 130.

Check the dataset's licence terms before using it outside internal work.

We only use the process variables. The Raman spectra make up most of the ~2.5 GB download and aren't needed here. The raw files and the prepared feature table both live in the project's Domino Dataset. Training always reads from a named snapshot, so any model can be traced back to the exact data it saw.

### Label and features

- **Label:** a batch is `fail = 1` when its final penicillin concentration falls below the threshold set in `src/prepare_data.py`. We use a yield threshold rather than the 10 fault batches alone, so the model has enough failures to learn from.
- **Features:** summaries of the first days of each run, such as mean, minimum and trend for dissolved oxygen, pH, temperature and substrate feed. Only data available at scoring time is used, so nothing from later in the run leaks into training.

## Getting started

1. **Environment.** Use the project's Domino environment. It's built from a Domino standard base image, with the packages in `requirements.txt` added at pinned versions. If you change a package, update both so local runs and Jobs stay identical.
2. **Workspace.** Start a JupyterLab or VS Code workspace on the project. A standard CPU hardware tier is plenty. `notebooks/01_eda.ipynb` is the best place to get a feel for the data.
3. **Prepare the data.**
   ```bash
   python src/prepare_data.py
   ```
4. **Train.** Run training as a Domino Job rather than from the notebook, so the run is recorded with its code commit, environment revision, hardware tier and data snapshot.
   ```bash
   python src/train.py --model xgboost
   ```
   Other options: `--model logreg` (baseline) and `--model random_forest`.

## Experiment tracking

`train.py` logs each run to MLflow: parameters, metrics (ROC AUC, recall on failed batches, precision), feature importances and the fitted model. Compare runs in the project's Experiments view.

We care most about **recall on failing batches**. Missing a bad batch costs far more than an extra review of a good one.

## Retraining and promotion

The Flow in `flows/batch_viability_flow.py` runs prepare, train and evaluate on a schedule as new batch data arrives. It produces a **candidate** model and compares it with the version in production.

**A retrained model never goes to production automatically.** Promotion goes through the Model Registry:

1. Register the candidate as a new version, with an updated model card: purpose, training data snapshot, metrics and known limits.
2. Quality reviews and approves it.
3. Only then is the endpoint moved to the new version.

The endpoint always serves one approved version, and every score records which version produced it.

## Model endpoint

`endpoint/predict.py` exposes `predict(batch)`, which takes one batch's early-run features and returns a failure risk and the main drivers behind it.

Example request:

```json
{
  "data": {
    "batch_id": "B-2417",
    "do_mean_d1_4": 12.8,
    "do_min_d1_4": 6.1,
    "ph_mean_d1_4": 6.48,
    "temp_mean_d1_4": 298.1,
    "feed_rate_mean_d1_4": 8.2
  }
}
```

Example response:

```json
{
  "batch_id": "B-2417",
  "risk_of_failure": 0.82,
  "model_version": "3",
  "top_drivers": ["do_min_d1_4", "feed_rate_mean_d1_4", "ph_mean_d1_4"]
}
```

The feature names above are examples. The exact list is whatever `prepare_data.py` produces, and the endpoint rejects requests with missing features.

## Batch Risk Monitor app

`app/app.py` is a Streamlit app for manufacturing engineers. It lists the batches running now with their risk score and status (On track, Watch, High risk), and shows the score's history and main drivers for a selected batch. It calls the model endpoint. It doesn't load the model itself, so the app always shows the approved production version.

## Limitations

- IndPenSim is simulated data. The pipeline carries over to real batch records, but the model, thresholds and features would need to be rebuilt and validated on them.
- The model is only as good as the process data behind it. A new raw material lot, equipment change or recipe change can shift the data, and the model should be re-evaluated before its scores are trusted.
- Risk thresholds in the app (Watch, High risk) are set for demonstration and should be agreed with the process and Quality teams before real use.

## Contact

Nora Kearns, maintainer. Questions and issues are welcome in the repo.
