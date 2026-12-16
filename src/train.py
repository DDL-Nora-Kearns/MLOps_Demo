"""Train a batch viability model and log it to Domino's experiment tracking (MLflow).

    python src/train.py --model logreg
    python src/train.py --model random_forest
    python src/train.py --model xgboost
    python src/train.py --model xgboost --register      # also register it in the Model Registry

Batches are split into train and test sets by batch, never by row, so no batch
appears on both sides. Run prepare_data.py first.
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
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import features  # noqa: E402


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


def feature_importance(pipe: Pipeline) -> pd.Series:
    model = pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    else:
        values = np.abs(model.coef_[0])
    return pd.Series(values, index=features.FEATURE_COLUMNS).sort_values(ascending=False)


def experiment_name() -> str:
    # Experiment names must be unique across a Domino deployment, so include the user.
    user = os.environ.get("DOMINO_STARTING_USERNAME", "local")
    return os.environ.get("MLFLOW_EXPERIMENT", f"batch-viability-{user}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["logreg", "random_forest", "xgboost"], default="xgboost")
    p.add_argument("--n-estimators", type=int, default=300)
    p.add_argument("--max-depth", type=int, default=None)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--C", type=float, default=0.5, help="logreg regularisation strength")
    p.add_argument("--threshold", type=float, default=0.5, help="risk above this counts as a predicted failure")
    p.add_argument("--register", action="store_true", help="register the model in the Model Registry")
    args = p.parse_args()

    table = pd.read_parquet(config.features_dir() / "training_features.parquet")
    X = table[features.FEATURE_COLUMNS]
    y = table["failed_qc"].astype(int)
    groups = table["batch_id"]

    # Hold out ~25% of batches, keeping the failure rate similar on both sides
    split = StratifiedGroupKFold(n_splits=round(1 / config.TEST_FRACTION), shuffle=True,
                                 random_state=config.RANDOM_STATE)
    train_idx, test_idx = next(split.split(X, y, groups))
    X_train, y_train, g_train = X.iloc[train_idx], y.iloc[train_idx], groups.iloc[train_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    mlflow.set_experiment(experiment_name())
    with mlflow.start_run(run_name=args.model):
        mlflow.log_params({k: v for k, v in vars(args).items() if k != "register"})
        mlflow.log_params({
            "train_batches": int(g_train.nunique()),
            "test_batches": int(groups.iloc[test_idx].nunique()),
            "scoring_days": f"{config.SCORING_DAYS[0]}-{config.SCORING_DAYS[-1]}",
            "data_dir": str(config.data_dir()),
        })
        mlflow.set_tags({
            "domino_project": os.environ.get("DOMINO_PROJECT_NAME", "local"),
            "domino_run_id": os.environ.get("DOMINO_RUN_ID", "local"),
            "git_commit": os.environ.get("DOMINO_GIT_COMMIT", os.environ.get("GIT_COMMIT", "unknown")),
        })

        # Cross-validated AUC on the training batches (grouped by batch)
        cv_pred = cross_val_predict(make_model(args.model, args), X_train, y_train,
                                    groups=g_train, cv=StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE),
                                    method="predict_proba")[:, 1]
        mlflow.log_metric("cv_roc_auc", roc_auc_score(y_train, cv_pred))

        # Final model on all training batches, scored on held-out batches
        pipe = make_model(args.model, args).fit(X_train, y_train)
        risk = pipe.predict_proba(X_test)[:, 1]
        pred = (risk >= args.threshold).astype(int)
        metrics = {
            "test_roc_auc": roc_auc_score(y_test, risk),
            "test_pr_auc": average_precision_score(y_test, risk),
            "test_recall_failed": recall_score(y_test, pred, zero_division=0),
            "test_precision_failed": precision_score(y_test, pred, zero_division=0),
        }
        # How well it separates batches on each scoring day (day 5 is the headline:
        # the last score before the day-6 decision point)
        for day in sorted(X_test["as_of_day"].unique()):
            mask = (X_test["as_of_day"] == day).values
            if y_test[mask].nunique() == 2:
                auc = roc_auc_score(y_test[mask], risk[mask])
                mlflow.log_metric("test_roc_auc_by_day", auc, step=int(day))
                if day == 5:
                    metrics["test_roc_auc_day5"] = auc
        mlflow.log_metrics(metrics)

        with tempfile.TemporaryDirectory() as tmp:
            imp = feature_importance(pipe)
            imp.rename("importance").to_csv(Path(tmp) / "feature_importance.csv")
            tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
            (Path(tmp) / "confusion_matrix.json").write_text(json.dumps(
                {"true_negative": int(tn), "false_positive": int(fp),
                 "false_negative": int(fn), "true_positive": int(tp)}, indent=2))
            mlflow.log_artifacts(tmp, artifact_path="evaluation")

        signature = infer_signature(X_train, pipe.predict_proba(X_train)[:, 1])
        mlflow.sklearn.log_model(
            pipe, "model",
            signature=signature,
            input_example=X_train.head(3),
            registered_model_name=config.REGISTERED_MODEL_NAME if args.register else None,
            # Classic pickle format: loads in older and newer MLflow alike
            serialization_format="cloudpickle",
            # The endpoint needs risk (a probability), not a 0/1 label
            pyfunc_predict_fn="predict_proba",
        )

        print(f"Experiment: {experiment_name()}")
        for k, v in metrics.items():
            print(f"  {k}: {v:.3f}")
        print("Top drivers:", ", ".join(imp.head(5).index))
        if args.register:
            print(f"Registered a new version of '{config.REGISTERED_MODEL_NAME}'")


if __name__ == "__main__":
    main()
