"""
train.py – MLflow-integrated training and evaluation pipeline for the
           activity classifier.

This script trains a scikit-learn classifier on labelled CSV data when
such data is available.  It is NOT required for the application to run:
the rule-based classifier in activity.py provides immediate functionality.

Expected CSV columns:
    head_direction (str), eye_state (str), ear (float),
    head_down_sec (float), label (str)

Usage:
    python train.py --data data/labelled/activity_labels.csv
                    --model models/activity_model

The trained model is saved in MLflow model format and loaded automatically
by activity.ActivityClassifier if present at models/activity_model.
"""

import argparse
import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ── Config ────────────────────────────────────────────────────────────────────

def _load_cfg() -> dict:
    cfg_path = Path(__file__).parent / "config.yaml"
    if cfg_path.exists():
        with open(cfg_path) as f:
            return yaml.safe_load(f) or {}
    return {}

CFG = _load_cfg()
_ML = CFG.get("mlflow", {})
TRACKING_URI    = _ML.get("tracking_uri", "mlruns")
EXPERIMENT_NAME = _ML.get("experiment_name", "ClassWatch-Activity-Classifier")

# ── Feature encoding ──────────────────────────────────────────────────────────

HEAD_MAP = {
    "Front": 0, "Left": 1, "Right": 2,
    "Head down": 3, "Head up": 4, "Unknown": 5,
}
EYE_MAP = {"Open": 0, "Possibly closed": 1, "Unknown": 2}


def encode_features(df: pd.DataFrame) -> np.ndarray:
    head = df["head_direction"].map(HEAD_MAP).fillna(5).astype(float)
    eye  = df["eye_state"].map(EYE_MAP).fillna(2).astype(float)
    ear  = df["ear"].astype(float)
    hd   = df["head_down_sec"].astype(float)
    return np.column_stack([head, eye, ear, hd])


# ── Training pipeline ─────────────────────────────────────────────────────────

def train(data_path: str, model_output: str, test_size: float = 0.2):
    data_path = Path(data_path)
    if not data_path.exists():
        print(f"[train.py] Data file not found: {data_path}")
        print("           Provide labelled CSV to run training.")
        print("           The rule-based classifier is active without it.")
        return

    df = pd.read_csv(data_path)
    required = {"head_direction", "eye_state", "ear", "head_down_sec", "label"}
    if not required.issubset(df.columns):
        print(f"[train.py] CSV must contain columns: {required}")
        return

    X = encode_features(df)
    y = df["label"].values

    if len(np.unique(y)) < 2:
        print("[train.py] At least 2 label classes required.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    # Set up MLflow
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    params = {
        "n_estimators": 100,
        "max_depth": 8,
        "min_samples_split": 4,
        "random_state": 42,
        "test_size": test_size,
        "n_training_samples": len(X_train),
        "n_test_samples": len(X_test),
    }

    with mlflow.start_run():
        mlflow.log_params(params)

        clf = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            random_state=params["random_state"],
        )
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)

        acc    = accuracy_score(y_test, y_pred)
        prec   = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec    = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1     = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        mlflow.log_metrics({
            "accuracy":  acc,
            "precision": prec,
            "recall":    rec,
            "f1_score":  f1,
        })

        report = classification_report(y_test, y_pred, zero_division=0)
        print("\n=== Classification Report ===")
        print(report)
        print(f"Accuracy : {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall   : {rec:.4f}")
        print(f"F1 Score : {f1:.4f}")

        # Save model
        model_path = Path(model_output)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        mlflow.sklearn.save_model(clf, str(model_path))
        mlflow.sklearn.log_model(clf, artifact_path="activity_model")

        print(f"\nModel saved to: {model_path}")
        print(f"MLflow run ID : {mlflow.active_run().info.run_id}")


# ── Inference latency monitor ─────────────────────────────────────────────────

def evaluate_latency(model_path: str, n_samples: int = 1000):
    """
    Measure per-sample inference latency on random feature vectors.
    Reports to stdout and logs to MLflow.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        print(f"[evaluate_latency] Model not found at {model_path}.")
        return

    import time
    import mlflow.sklearn

    clf = mlflow.sklearn.load_model(str(model_path))
    rng = np.random.default_rng(42)
    X = rng.uniform(0, 5, (n_samples, 4))

    start = time.perf_counter()
    for x in X:
        clf.predict([x])
    elapsed = time.perf_counter() - start

    avg_ms = (elapsed / n_samples) * 1000
    print(f"Avg inference latency: {avg_ms:.4f} ms/sample over {n_samples} samples")

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name="latency_eval"):
        mlflow.log_metric("avg_inference_latency_ms", avg_ms)
        mlflow.log_param("n_samples", n_samples)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ClassWatch AI – Activity Classifier Training")
    parser.add_argument(
        "--data", default="data/labelled/activity_labels.csv",
        help="Path to labelled CSV data file",
    )
    parser.add_argument(
        "--model", default="models/activity_model",
        help="Output path for the trained model",
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2,
        help="Fraction of data to hold out for testing",
    )
    parser.add_argument(
        "--eval-latency", action="store_true",
        help="Evaluate inference latency after training",
    )
    args = parser.parse_args()

    train(args.data, args.model, args.test_size)
    if args.eval_latency:
        evaluate_latency(args.model)
