"""Train the batch viability model and log it to Domino experiment tracking (MLflow).

One script covers both the first training and every retraining. It gathers every
batch whose QC outcome is known, builds features, trains, evaluates on held-out
batches, and logs the run.

    # First training: historical batches only
    python src/train.py --model xgboost

    # Retraining: historical batches plus newer batches that have since finished
    python src/train.py --model xgboost --recent-dir /mnt/netapp-volumes/<recent-volume>

    # Register the model in the Model Registry
    python src/train.py --model xgboost --register

Models: logreg (baseline), random_forest, xgboost. Run as a Domino Job with the
Historical_Batch_Viability NetApp Volume attached.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import features  # noqa: E402


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_training_data(recent_dir=None):
    """Hourly process data for every batch with a known outcome, plus records and outcomes.

    Historical and recent batches are read from their own files and only combined
    here, in memory, for training. The files themselves stay separate.
    """
    hist_dir = config.HISTORICAL_DIR
    process = features.clean(pd.read_csv(config.require(hist_dir / config.HISTORICAL_FILE)))
    records = pd.read_csv(config.require(hist_dir / config.HISTORICAL_RECORDS_FILE))
    outcomes = pd.read_csv(config.require(hist_dir / config.HISTORICAL_OUTCOMES_FILE))
    check_consistent(process, records, outcomes)
    sources = {"historical_batches": int(process["batch_id"].nunique()), "recent_batches": 0}

    if recent_dir:
        recent_dir = Path(recent_dir)
        recent_outcomes_file = recent_dir / config.RECENT_OUTCOMES_FILE
        recent = features.load_live(recent_dir)
        if recent_outcomes_file.exists() and not recent.empty:
            recent_outcomes = pd.read_csv(recent_outcomes_file)
            recent_records = pd.read_csv(config.require(recent_dir / config.RECENT_RECORDS_FILE))
            # Only recent batches that have finished and have a QC outcome
            done = set(recent_outcomes["batch_id"]) - set(process["batch_id"])
            recent = recent[recent["batch_id"].isin(done)]
            sources["recent_batches"] = int(recent["batch_id"].nunique())
            process = pd.concat([process, recent], ignore_index=True)
            records = pd.concat([records, recent_records], ignore_index=True)
            outcomes = pd.concat([outcomes, recent_outcomes[recent_outcomes["batch_id"].isin(done)]],
                                 ignore_index=True)
        else:
            print(f"No finished recent batches with outcomes in {recent_dir}; training on history only.")

    process = process[process["batch_id"].isin(outcomes["batch_id"])]
    return process, records, outcomes.set_index("batch_id"), sources


def check_consistent(process, records, outcomes):
    """Stop early if the three historical files don't describe the same batches
    (for example, one of them is from an older export)."""
    ids = {
        config.HISTORICAL_FILE: set(process["batch_id"]),
        config.HISTORICAL_RECORDS_FILE: set(records["batch_id"]),
        config.HISTORICAL_OUTCOMES_FILE: set(outcomes["batch_id"]),
    }
    if len({frozenset(v) for v in ids.values()}) > 1:
        detail = "; ".join(f"{name}: {len(v)} batches ({min(v)} to {max(v)})" for name, v in ids.items())
        raise ValueError("The historical files don't cover the same batches. "
                         f"Re-upload all three from the same export. {detail}")


def build_training_table(process, records, outcomes):
    """One row per batch per scoring day, with the label."""
    tables = [features.build_features(process, records, as_of_day=day) for day in config.SCORING_DAYS]
    table = pd.concat(tables).join(outcomes[["failed_qc"]], how="inner")
    return table.reset_index()


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def make_model(name: str, args) -> Pipeline:
    if name == "logreg":
        clf = LogisticRegression(C=args.C, class_weight="balanced", max_iter=5000)
        return Pipeline([("scale", StandardScaler()), ("model", clf)])
    if name == "random_forest":
        clf = RandomForestClassifier(n_estimators=args.n_estimators, max_depth=args.max_depth,
                                     min_samples_leaf=5, class_weight="balanced",
                                     random_state=config.RANDOM_STATE, n_jobs=-1)
        return Pipeline([("model", clf)])
    if name == "xgboost":
        from xgboost import XGBClassifier
        clf = XGBClassifier(n_estimators=args.n_estimators, max_depth=args.max_depth or 3,
                            learning_rate=args.learning_rate, subsample=0.8, colsample_bytree=0.8,
                            eval_metric="logloss", random_state=config.RANDOM_STATE)
        return Pipeline([("model", clf)])
    raise ValueError(f"Unknown model: {name}")


def model_params(args) -> dict:
    """Only the settings the chosen model actually uses."""
    if args.model == "logreg":
        return {"C": args.C}
    if args.model == "random_forest":
        return {"n_estimators": args.n_estimators, "max_depth": args.max_depth or "none"}
    return {"n_estimators": args.n_estimators, "max_depth": args.max_depth or 3,
            "learning_rate": args.learning_rate}


def classification_metrics(y_true, risk, threshold, prefix=""):
    """How well the model separates failing from passing batches."""
    pred = (risk >= threshold).astype(int)
    m = {
        "roc_auc": roc_auc_score(y_true, risk),
        "pr_auc": average_precision_score(y_true, risk),
        "recall_failed": recall_score(y_true, pred, zero_division=0),
        "precision_failed": precision_score(y_true, pred, zero_division=0),
        "f1_failed": f1_score(y_true, pred, zero_division=0),
        "accuracy": accuracy_score(y_true, pred),
        "brier_score": brier_score_loss(y_true, risk),
    }
    return {f"{prefix}{k}": float(v) for k, v in m.items()}


def feature_importance(pipe: Pipeline) -> pd.Series:
    model = pipe.named_steps["model"]
    values = model.feature_importances_ if hasattr(model, "feature_importances_") else np.abs(model.coef_[0])
    return pd.Series(values, index=features.FEATURE_COLUMNS).sort_values(ascending=False)


def experiment_name() -> str:
    # Experiment names must be unique across a Domino deployment, so include the user.
    user = os.environ.get("DOMINO_STARTING_USERNAME", "local")
    return os.environ.get("MLFLOW_EXPERIMENT", f"batch-viability-{user}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["logreg", "random_forest", "xgboost"], default="xgboost")
    p.add_argument("--recent-dir", default=config.RECENT_DIR,
                   help="folder of per-day files for newer batches; finished ones with an outcome are added")
    p.add_argument("--n-estimators", type=int, default=300)
    p.add_argument("--max-depth", type=int, default=None)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--C", type=float, default=0.5, help="logreg regularisation strength")
    p.add_argument("--threshold", type=float, default=0.5, help="risk above this counts as a predicted failure")
    p.add_argument("--register", action="store_true", help="register the model in the Model Registry")
    args = p.parse_args()

    # 1. Data
    process, records, outcomes, sources = load_training_data(args.recent_dir)
    table = build_training_table(process, records, outcomes)
    X = table[features.FEATURE_COLUMNS]
    y = table["failed_qc"].astype(int)
    groups = table["batch_id"]
    print(f"Training data: {sources['historical_batches']} historical + {sources['recent_batches']} recent batches, "
          f"{len(table)} rows, failure rate {outcomes.loc[groups.unique(), 'failed_qc'].mean():.2f}")

    # 2. Hold out ~25% of batches (never split a batch), keeping the failure rate similar
    split = StratifiedGroupKFold(n_splits=round(1 / config.TEST_FRACTION), shuffle=True,
                                 random_state=config.RANDOM_STATE)
    train_idx, test_idx = next(split.split(X, y, groups))
    X_train, y_train, g_train = X.iloc[train_idx], y.iloc[train_idx], groups.iloc[train_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    mlflow.set_experiment(experiment_name())
    with mlflow.start_run(run_name=args.model):
        mlflow.log_params({"model": args.model, "threshold": args.threshold, **model_params(args)})
        mlflow.set_tags({
            "domino_project": os.environ.get("DOMINO_PROJECT_NAME", "local"),
            "domino_run_id": os.environ.get("DOMINO_RUN_ID", "local"),
            "training_type": "retrain" if sources["recent_batches"] else "initial",
        })

        # 3. Cross-validated AUC on the training batches
        cv_pred = cross_val_predict(
            make_model(args.model, args), X_train, y_train, groups=g_train,
            cv=StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE),
            method="predict_proba")[:, 1]
        cv_auc = roc_auc_score(y_train, cv_pred)

        # 4. Fit on all training batches, score the held-out batches
        pipe = make_model(args.model, args).fit(X_train, y_train)
        risk = pipe.predict_proba(X_test)[:, 1]
        pred = (risk >= args.threshold).astype(int)
        metrics = {"cv_roc_auc": cv_auc, **classification_metrics(y_test, risk, args.threshold, prefix="test_")}

        # Day 5 is the headline: the last score before the day-6 decision point
        day5 = (X_test["as_of_day"] == 5).values
        metrics.update(classification_metrics(y_test[day5], risk[day5], args.threshold, prefix="day5_"))
        mlflow.log_metrics(metrics)

        # How well it separates batches on each run day (a line chart in the run's metrics)
        for day in sorted(X_test["as_of_day"].unique()):
            mask = (X_test["as_of_day"] == day).values
            if y_test[mask].nunique() == 2:
                mlflow.log_metric("roc_auc_by_day", roc_auc_score(y_test[mask], risk[mask]), step=int(day))
                mlflow.log_metric("recall_failed_by_day",
                                  recall_score(y_test[mask], pred[mask], zero_division=0), step=int(day))

        # 5. Evaluation artifacts
        imp = feature_importance(pipe)
        with tempfile.TemporaryDirectory() as tmp:
            imp.rename("importance").to_csv(Path(tmp) / "feature_importance.csv")
            tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
            (Path(tmp) / "confusion_matrix.json").write_text(json.dumps(
                {"true_negative": int(tn), "false_positive": int(fp),
                 "false_negative": int(fn), "true_positive": int(tp)}, indent=2))
            mlflow.log_artifacts(tmp, artifact_path="evaluation")

        # 6. The model itself (returns risk, not a 0/1 label)
        mlflow.sklearn.log_model(
            pipe, "model",
            signature=infer_signature(X_train, pipe.predict_proba(X_train)[:, 1]),
            input_example=X_train.head(3),
            registered_model_name=config.REGISTERED_MODEL_NAME if args.register else None,
            serialization_format="cloudpickle",   # loads in older and newer MLflow alike
            pyfunc_predict_fn="predict_proba",
        )

        print(f"Experiment: {experiment_name()}")
        for k in ["cv_roc_auc", "test_roc_auc", "test_recall_failed", "test_precision_failed",
                  "day5_roc_auc", "day5_recall_failed"]:
            if k in metrics:
                print(f"  {k}: {metrics[k]:.3f}")
        print("Top drivers:", ", ".join(imp.head(5).index))
        if args.register:
            print(f"Registered a new version of '{config.REGISTERED_MODEL_NAME}'")


if __name__ == "__main__":
    main()
