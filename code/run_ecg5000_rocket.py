"""
ROCKET time-series classification experiment for the ECG5000 dataset.

Expected data format:
  ECG5000_TRAIN.txt and ECG5000_TEST.txt
Each row: class_label followed by 140 time-series values (whitespace separated).

Run from the repository root:
  python code/run_ecg5000_rocket.py --kernels 10000 --seed 42
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from numba import njit
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# NumPy 2.0 removed np.NINF. The original ROCKET function file uses it.
# Restore the alias before importing the original implementation.
if not hasattr(np, "NINF"):
    np.NINF = -np.inf

from rocket_functions import generate_kernels, apply_kernels


@njit
def seed_numba(seed):
    """Seed Numba's random generator for repeatable kernel generation."""
    np.random.seed(seed)


def load_ucr_txt(path):
    """Load UCR .txt: first column is label; remaining columns are samples."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")
    arr = np.loadtxt(path, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected 2D data with label + values: {path}")
    if not np.isfinite(arr).all():
        raise ValueError(f"Found NaN or infinite values in {path}")
    y = arr[:, 0].astype(np.int32)
    X = arr[:, 1:].astype(np.float64)
    return X, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/ECG5000/ECG5000_TRAIN.txt")
    parser.add_argument("--test", default="data/ECG5000/ECG5000_TEST.txt")
    parser.add_argument("--output", default="results_ecg5000")
    parser.add_argument("--kernels", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    X_train, y_train = load_ucr_txt(args.train)
    X_test, y_test = load_ucr_txt(args.test)

    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError("Train and test series lengths do not match.")
    if set(np.unique(y_test)) - set(np.unique(y_train)):
        raise ValueError("Test data contains a class not present in training data.")

    print(f"Training: {X_train.shape[0]} samples x {X_train.shape[1]} time points")
    print(f"Testing : {X_test.shape[0]} samples x {X_test.shape[1]} time points")
    print(f"Classes : {np.unique(y_train).tolist()}")
    print(f"Kernels : {args.kernels}")

    seed_numba(args.seed)
    total_start = time.perf_counter()

    t0 = time.perf_counter()
    kernels = generate_kernels(X_train.shape[-1], args.kernels)
    kernel_generation_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    X_train_transform = apply_kernels(X_train, kernels)
    train_transform_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    X_test_transform = apply_kernels(X_test, kernels)
    test_transform_seconds = time.perf_counter() - t0

    # Modern replacement for the old RidgeClassifierCV(normalize=True)
    # used in the original 2020 script. StandardScaler is fitted on training
    # features only, then applied to test features through the pipeline.
    classifier = make_pipeline(
        StandardScaler(),
        RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
    )

    t0 = time.perf_counter()
    classifier.fit(X_train_transform, y_train)
    classifier_fit_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    predictions = classifier.predict(X_test_transform)
    prediction_seconds = time.perf_counter() - t0

    total_seconds = time.perf_counter() - total_start
    labels = np.unique(np.concatenate([y_train, y_test]))
    accuracy = accuracy_score(y_test, predictions)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test, predictions, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_test, predictions, average="weighted", zero_division=0
    )

    summary = {
        "dataset": "ECG5000",
        "algorithm": "ROCKET + StandardScaler + RidgeClassifierCV",
        "random_seed": args.seed,
        "num_kernels": args.kernels,
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "series_length": int(X_train.shape[1]),
        "num_classes": int(len(labels)),
        "accuracy": float(accuracy),
        "macro_precision": float(p_macro),
        "macro_recall": float(r_macro),
        "macro_f1": float(f1_macro),
        "weighted_precision": float(p_weighted),
        "weighted_recall": float(r_weighted),
        "weighted_f1": float(f1_weighted),
        "kernel_generation_seconds": float(kernel_generation_seconds),
        "train_transform_seconds": float(train_transform_seconds),
        "classifier_fit_seconds": float(classifier_fit_seconds),
        "test_transform_seconds": float(test_transform_seconds),
        "prediction_seconds": float(prediction_seconds),
        "training_seconds": float(kernel_generation_seconds + train_transform_seconds + classifier_fit_seconds),
        "testing_seconds": float(test_transform_seconds + prediction_seconds),
        "total_seconds": float(total_seconds),
    }

    pd.DataFrame([summary]).to_csv(
        os.path.join(args.output, "metrics_summary.csv"), index=False
    )
    report = classification_report(
        y_test, predictions, labels=labels, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(
        os.path.join(args.output, "classification_report.csv"), index_label="class"
    )
    pd.DataFrame(
        confusion_matrix(y_test, predictions, labels=labels),
        index=[f"actual_{x}" for x in labels],
        columns=[f"predicted_{x}" for x in labels],
    ).to_csv(os.path.join(args.output, "confusion_matrix.csv"))
    pd.DataFrame({"actual_label": y_test, "predicted_label": predictions}).to_csv(
        os.path.join(args.output, "predictions.csv"), index=False
    )
    with open(os.path.join(args.output, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n===== TEST RESULTS =====")
    print(f"Accuracy          : {accuracy:.4f}")
    print(f"Macro precision  : {p_macro:.4f}")
    print(f"Macro recall     : {r_macro:.4f}")
    print(f"Macro F1         : {f1_macro:.4f}")
    print(f"Weighted F1      : {f1_weighted:.4f}")
    print(f"Training time    : {summary['training_seconds']:.3f} sec")
    print(f"Testing time     : {summary['testing_seconds']:.3f} sec")
    print(f"Total time       : {total_seconds:.3f} sec")
    print("\n", classification_report(y_test, predictions, zero_division=0))
    print(f"Saved metrics and predictions in: {args.output}")


if __name__ == "__main__":
    main()
