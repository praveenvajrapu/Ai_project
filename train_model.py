"""
Machine Learning Model Training Pipeline for GestureFolder.

Loads dataset from CSV, performs data validation, executes session-aware
train/val/test splits to avoid frame leakage, trains a RandomForestClassifier,
evaluates performance metrics, and serializes the model with complete metadata.
"""

import os
import sys
import json
import time
import argparse
from typing import Dict, Any, Tuple, Optional
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# Ensure utils directory is on path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from utils.feature_extractor import get_feature_names, TOTAL_FEATURES


DEFAULT_DATASET = os.path.join("dataset", "gesture_data.csv")
DEFAULT_MODEL_OUT = "gesture_model.pkl"
SECONDARY_MODEL_DIR = "models"
MIN_SAMPLES_PER_CLASS_RECOMMENDED = 10


def load_and_validate_dataset(csv_path: str) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Load CSV, perform validation checks, handle missing/invalid values,
    and return (X, y, sessions).

    Args:
        csv_path: Path to dataset CSV file.

    Returns:
        Tuple of (features: np.ndarray, labels: np.ndarray, session_ids: Optional[np.ndarray])
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset file does not exist: {csv_path}")

    print(f"\n[Dataset Loader] Loading dataset from: {csv_path}")

    feature_names = get_feature_names()
    expected_feature_count = len(feature_names)  # 126

    sessions_list = []
    labels_list = []
    features_list = []

    with open(csv_path, "r", encoding="utf-8") as f:
        header_line = f.readline().strip()
        headers = [h.strip() for h in header_line.split(",") if h.strip()]

        has_session = ("session_id" in headers)
        label_idx = headers.index("label") if "label" in headers else (1 if has_session else 0)
        feature_start_idx = label_idx + 1

        line_num = 1
        corrupted_rows = 0

        for line in f:
            line_num += 1
            line = line.strip()
            if not line:
                continue

            parts = [p.strip() for p in line.split(",")]
            if len(parts) < feature_start_idx + expected_feature_count:
                corrupted_rows += 1
                continue

            try:
                session_val = parts[0] if has_session else f"row_{line_num}"
                label_val = int(parts[label_idx])
                raw_feats = [float(x) for x in parts[feature_start_idx : feature_start_idx + expected_feature_count]]

                # Validate no NaN or Inf
                feats_arr = np.array(raw_feats, dtype=np.float32)
                if np.isnan(feats_arr).any() or np.isinf(feats_arr).any():
                    corrupted_rows += 1
                    continue

                sessions_list.append(session_val)
                labels_list.append(label_val)
                features_list.append(feats_arr)

            except (ValueError, IndexError):
                corrupted_rows += 1
                continue

    if corrupted_rows > 0:
        print(f"[Dataset Loader] Warning: Ignored {corrupted_rows} malformed/invalid row(s).")

    total_samples = len(labels_list)
    if total_samples == 0:
        raise ValueError(f"Dataset in {csv_path} contains 0 valid samples.")

    X = np.vstack(features_list).astype(np.float32)
    y = np.array(labels_list, dtype=np.int32)
    sessions = np.array(sessions_list) if has_session else None

    print(f"[Dataset Loader] Successfully loaded {total_samples} samples.")
    print(f"[Dataset Loader] Feature dimension: {X.shape[1]} (Expected: {expected_feature_count})")

    # Inspect class balance
    unique_classes, counts = np.unique(y, return_counts=True)
    class_distribution = dict(zip(unique_classes, counts))
    print("\n[Dataset Loader] Class Distribution:")
    for cls_id in range(11):
        cnt = class_distribution.get(cls_id, 0)
        warning = "" if cnt >= MIN_SAMPLES_PER_CLASS_RECOMMENDED else " (LOW SAMPLES!)"
        print(f"  Class {cls_id:2d}: {cnt:4d} samples{warning}")

    return X, y, sessions


def train_gesture_model(
    csv_path: str = DEFAULT_DATASET,
    output_path: str = DEFAULT_MODEL_OUT,
    confidence_threshold: float = 0.80,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Execute full training pipeline:
    1. Load and validate data.
    2. Session-aware split (avoids consecutive-frame data leakage).
    3. Train RandomForestClassifier.
    4. Comprehensive metric evaluation.
    5. Save model and metadata with Joblib.

    Returns:
        Dictionary of evaluation results.
    """
    X, y, sessions = load_and_validate_dataset(csv_path)

    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        raise ValueError(f"At least 2 distinct classes are required to train. Found: {list(unique_classes)}")

    # Session-aware splitting to avoid leakage from adjacent webcam frames
    has_multiple_sessions = sessions is not None and len(np.unique(sessions)) > 3
    if has_multiple_sessions:
        print("\n[Split] Performing Session-Based Group Split (prevents frame leakage)...")
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(gss.split(X, y, groups=sessions))
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
    else:
        print("\n[Split] Performing Stratified Shuffle Split...")
        # Check minimum class count for stratify
        _, class_counts = np.unique(y, return_counts=True)
        can_stratify = (min(class_counts) >= 2)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y if can_stratify else None,
        )

    print(f"  Training samples:   {len(X_train)}")
    print(f"  Testing samples:    {len(X_test)}")

    # Train Random Forest Classifier with robust hyperparameters
    print("\n[Training] Training RandomForestClassifier...")
    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=25,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )

    t0 = time.time()
    clf.fit(X_train, y_train)
    fit_duration = time.time() - t0
    print(f"[Training] Model training completed in {fit_duration:.2f} seconds.")

    # Predictions and evaluation
    y_pred = clf.predict(X_test)

    # Actual metrics calculation
    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    prec_weighted = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
    rec_weighted = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1_mac = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_wt = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    clf_report = classification_report(y_test, y_pred, zero_division=0)
    conf_matrix = confusion_matrix(y_test, y_pred)

    print("\n" + "=" * 65)
    print(" MODEL EVALUATION METRICS (TEST SET)")
    print("=" * 65)
    print(f" Accuracy:              {acc:.4f} ({acc * 100:.2f}%)")
    print(f" Precision (Macro):     {prec_macro:.4f}")
    print(f" Precision (Weighted):  {prec_weighted:.4f}")
    print(f" Recall (Macro):        {rec_macro:.4f}")
    print(f" Recall (Weighted):     {rec_weighted:.4f}")
    print(f" F1-Score (Macro):      {f1_mac:.4f}")
    print(f" F1-Score (Weighted):   {f1_wt:.4f}")
    print("\nClassification Report:")
    print(clf_report)
    print("Confusion Matrix:")
    print(conf_matrix)
    print("=" * 65)

    # Metadata dictionary
    metadata = {
        "model_type": "RandomForestClassifier",
        "feature_count": int(clf.n_features_in_),
        "classes": [int(c) for c in clf.classes_],
        "confidence_threshold": float(confidence_threshold),
        "feature_extraction_version": "1.0",
        "dataset_total_samples": int(len(X)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "test_accuracy": float(acc),
        "test_f1_macro": float(f1_mac),
        "test_f1_weighted": float(f1_wt),
        "trained_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    payload = {
        "model": clf,
        "metadata": metadata,
    }

    # Save to primary location
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    joblib.dump(payload, output_path)
    print(f"\n[Model Serialization] Model successfully saved to: {output_path}")

    # Also save copy in models/ directory
    os.makedirs(SECONDARY_MODEL_DIR, exist_ok=True)
    secondary_model_path = os.path.join(SECONDARY_MODEL_DIR, os.path.basename(output_path))
    joblib.dump(payload, secondary_model_path)
    print(f"[Model Serialization] Backup model saved to: {secondary_model_path}")

    # Write human-readable metadata JSON
    meta_json_path = os.path.join(SECONDARY_MODEL_DIR, "model_metadata.json")
    with open(meta_json_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    print(f"[Model Serialization] Model metadata saved to: {meta_json_path}\n")

    return {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_mac,
        "metadata": metadata,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RandomForest gesture classifier")
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET, help="Path to input dataset CSV")
    parser.add_argument("--output", type=str, default=DEFAULT_MODEL_OUT, help="Path to output model.pkl")
    parser.add_argument("--confidence", type=float, default=0.80, help="Confidence threshold")
    args = parser.parse_args()

    try:
        train_gesture_model(
            csv_path=args.dataset,
            output_path=args.output,
            confidence_threshold=args.confidence,
        )
    except Exception as err:
        print(f"\n[Training Error] {err}")
        sys.exit(1)
