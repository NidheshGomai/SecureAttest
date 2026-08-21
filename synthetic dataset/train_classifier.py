"""
SecureAttest — Synthetic Data Classifier Training
====================================================

Trains a Random Forest on the synthetic SecureAttest dataset using
per-row raw features (current, voltage, IMU deltas, temp, reed switch,
hash_ok, rf_flag). Uses the pre-assigned episode-based train/val/test
split from generation to avoid leakage.

Outputs: accuracy, per-class precision/recall/F1, and confusion matrix.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from pathlib import Path
import json
import joblib

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "secureattest_synthetic_dataset.csv"
OUT_DIR = BASE_DIR
SAVED_MODEL_DIR = BASE_DIR.parent / "ml_models" / "saved"

FEATURES = [
    "current_ma", "voltage_v", "imu_accel_delta", "imu_gyro_delta",
    "temperature_c", "reed_switch", "hash_ok", "rf_flag"
]
LABEL = "attack_type_id"


def main():
    df = pd.read_csv(DATA_PATH)

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    X_train, y_train = train_df[FEATURES], train_df[LABEL]
    X_val, y_val = val_df[FEATURES], val_df[LABEL]
    X_test, y_test = test_df[FEATURES], test_df[LABEL]

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        class_weight="balanced",
    )
    clf.fit(X_train, y_train)

    # Validation check
    val_preds = clf.predict(X_val)
    val_acc = accuracy_score(y_val, val_preds)

    # Final test evaluation
    test_preds = clf.predict(X_test)
    test_acc = accuracy_score(y_test, test_preds)

    label_names = (
        df[["attack_type_id", "attack_type"]]
        .drop_duplicates()
        .sort_values("attack_type_id")["attack_type"]
        .tolist()
    )

    report = classification_report(
        y_test, test_preds, target_names=label_names, output_dict=True
    )
    report_text = classification_report(y_test, test_preds, target_names=label_names)

    cm = confusion_matrix(y_test, test_preds)

    feature_importance = dict(zip(FEATURES, clf.feature_importances_.round(4).tolist()))

    print(f"Validation accuracy: {val_acc:.4f}")
    print(f"Test accuracy: {test_acc:.4f}\n")
    print("Per-class report:")
    print(report_text)
    print("Confusion matrix (rows=true, cols=predicted):")
    print(pd.DataFrame(cm, index=label_names, columns=label_names))
    print("\nFeature importances:")
    for k, v in sorted(feature_importance.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")

    # Save detailed results
    results = {
        "validation_accuracy": val_acc,
        "test_accuracy": test_acc,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "class_labels": label_names,
        "feature_importance": feature_importance,
    }
    with open(OUT_DIR / "training_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Save model binary for backend integration
    SAVED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, SAVED_MODEL_DIR / "synthetic_tamper_model.joblib")
    with open(SAVED_MODEL_DIR / "synthetic_tamper_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved detailed results to {OUT_DIR / 'training_results.json'}")
    print(f"Saved model binary to {SAVED_MODEL_DIR / 'synthetic_tamper_model.joblib'}")


if __name__ == "__main__":
    main()
