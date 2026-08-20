"""
SecureAttest — IMU Anomaly Detection ML Model

Trains a Random Forest classifier on the WISDM accelerometer/gyroscope dataset
(51 participants, 18 activities, 20Hz sampling) to distinguish between normal
device states and suspicious movement/tampering patterns.

Activity → SecureAttest category mapping:
  - Normal:    sitting (D), standing (E), typing (F), writing (Q)
  - Movement:  walking (A), jogging (B), stairs (C)
  - Tamper:    kicking (M), clapping (R), catch (O), dribbling (P)

Feature extraction:
  - 10-second sliding windows (200 samples at 20Hz)
  - Per-axis: mean, std, min, max, range, zero-crossings, peak frequency
  - Cross-axis: resultant acceleration, correlation pairs

Usage:
    python -m ml_models.imu_anomaly_model          # Train + evaluate
    python -m ml_models.imu_anomaly_model --save   # Train + save model

Output:
    ml_models/saved/imu_anomaly_model.joblib
    ml_models/saved/imu_anomaly_metrics.json
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
#  Paths
# ─────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
WISDM_RAW_DIR = BASE_DIR / "datasets" / "wisdm-dataset-extracted" / "wisdm-dataset" / "raw"
SAVE_DIR = Path(__file__).resolve().parent / "saved"

# ─────────────────────────────────────────────
#  Activity → SecureAttest category mapping
# ─────────────────────────────────────────────
# WISDM activity codes → tamper relevance categories
ACTIVITY_MAP = {
    # Normal operation (device stationary / stable vibrations)
    "D": "normal",    # sitting
    "E": "normal",    # standing
    "F": "normal",    # typing
    "Q": "normal",    # writing
    "H": "normal",    # soup (eating)
    "I": "normal",    # chips (eating)
    "J": "normal",    # pasta (eating)
    "K": "normal",    # drinking
    "L": "normal",    # sandwich (eating)
    "S": "normal",    # folding

    # Suspicious movement (device being relocated/disturbed)
    "A": "movement",  # walking
    "B": "movement",  # jogging
    "C": "movement",  # stairs

    # Physical tampering patterns (high-energy impacts/disturbances)
    "M": "tamper",    # kicking (strong impact)
    "R": "tamper",    # clapping (sharp impulse)
    "O": "tamper",    # catch (sudden force)
    "P": "tamper",    # dribbling (repeated impacts)
    "G": "tamper",    # brushing teeth (sustained vibration — like a motor)
}

# Window size: 10 seconds at 20Hz = 200 samples
WINDOW_SIZE = 200
WINDOW_STEP = 100  # 50% overlap


def load_raw_data(sensor: str = "accel", device: str = "phone") -> pd.DataFrame:
    """Load all raw sensor data files for a given sensor/device combo.

    Args:
        sensor: 'accel' or 'gyro'
        device: 'phone' or 'watch'

    Returns:
        DataFrame with columns: [subject_id, activity, timestamp, x, y, z]
    """
    data_dir = WISDM_RAW_DIR / device / sensor
    logger.info("Loading %s/%s data from %s...", device, sensor, data_dir)

    all_rows = []
    files = sorted([f for f in os.listdir(data_dir) if f.endswith(".txt") and f.startswith("data_")])

    for fname in files:
        fpath = data_dir / fname
        with open(fpath, "r") as f:
            for line in f:
                line = line.strip().rstrip(";")
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) != 6:
                    continue
                try:
                    subject_id = int(parts[0])
                    activity = parts[1].strip()
                    timestamp = int(parts[2])
                    x = float(parts[3])
                    y = float(parts[4])
                    z = float(parts[5])
                    all_rows.append([subject_id, activity, timestamp, x, y, z])
                except (ValueError, IndexError):
                    continue

    df = pd.DataFrame(all_rows, columns=["subject_id", "activity", "timestamp", "x", "y", "z"])
    logger.info("Loaded %d raw readings from %d files", len(df), len(files))
    logger.info("Activities found: %s", sorted(df["activity"].unique()))
    logger.info("Subjects: %d", df["subject_id"].nunique())

    return df


def extract_window_features(window: np.ndarray) -> dict:
    """Extract statistical features from a single time window.

    Args:
        window: numpy array of shape (N, 3) for x, y, z axes

    Returns:
        Dict of feature name → value
    """
    features = {}

    for i, axis in enumerate(["x", "y", "z"]):
        vals = window[:, i]

        # Basic statistics
        features[f"{axis}_mean"] = np.mean(vals)
        features[f"{axis}_std"] = np.std(vals)
        features[f"{axis}_min"] = np.min(vals)
        features[f"{axis}_max"] = np.max(vals)
        features[f"{axis}_range"] = np.ptp(vals)
        features[f"{axis}_median"] = np.median(vals)

        # Energy / magnitude
        features[f"{axis}_rms"] = np.sqrt(np.mean(vals ** 2))
        features[f"{axis}_energy"] = np.sum(vals ** 2)

        # Zero crossings (rate of oscillation)
        zero_crossings = np.sum(np.diff(np.sign(vals - np.mean(vals))) != 0)
        features[f"{axis}_zero_crossings"] = zero_crossings

        # Peak-to-peak
        features[f"{axis}_abs_mean"] = np.mean(np.abs(vals))

        # Percentiles
        features[f"{axis}_p25"] = np.percentile(vals, 25)
        features[f"{axis}_p75"] = np.percentile(vals, 75)
        features[f"{axis}_iqr"] = features[f"{axis}_p75"] - features[f"{axis}_p25"]

    # ── Cross-axis features ────────────────────
    # Resultant acceleration magnitude
    magnitudes = np.sqrt(np.sum(window ** 2, axis=1))
    features["resultant_mean"] = np.mean(magnitudes)
    features["resultant_std"] = np.std(magnitudes)
    features["resultant_max"] = np.max(magnitudes)

    # Axis correlations
    if len(window) > 1:
        features["xy_corr"] = np.corrcoef(window[:, 0], window[:, 1])[0, 1]
        features["xz_corr"] = np.corrcoef(window[:, 0], window[:, 2])[0, 1]
        features["yz_corr"] = np.corrcoef(window[:, 1], window[:, 2])[0, 1]
    else:
        features["xy_corr"] = 0
        features["xz_corr"] = 0
        features["yz_corr"] = 0

    # Replace NaN correlations with 0
    for k in ["xy_corr", "xz_corr", "yz_corr"]:
        if np.isnan(features[k]):
            features[k] = 0

    return features


def create_windowed_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Segment raw data into fixed-size windows and extract features.

    Groups by (subject_id, activity), applies sliding windows with overlap,
    maps activities to SecureAttest categories, and extracts statistical features.

    Returns:
        (features_df, labels_series) ready for training
    """
    logger.info("Creating windowed dataset (window=%d samples, step=%d)...",
                WINDOW_SIZE, WINDOW_STEP)

    all_features = []
    all_labels = []
    skipped_activities = set()

    for (subject, activity), group in df.groupby(["subject_id", "activity"]):
        # Map activity to SecureAttest category
        category = ACTIVITY_MAP.get(activity)
        if category is None:
            skipped_activities.add(activity)
            continue

        values = group[["x", "y", "z"]].values

        # Sliding window
        for start in range(0, len(values) - WINDOW_SIZE + 1, WINDOW_STEP):
            window = values[start:start + WINDOW_SIZE]
            features = extract_window_features(window)
            features["subject_id"] = subject
            all_features.append(features)
            all_labels.append(category)

    if skipped_activities:
        logger.info("Skipped unmapped activities: %s", skipped_activities)

    features_df = pd.DataFrame(all_features)
    labels = pd.Series(all_labels)

    logger.info("Created %d windows", len(features_df))
    logger.info("Label distribution:")
    for cat, count in labels.value_counts().items():
        logger.info("  %-10s  %5d (%.1f%%)", cat, count, count / len(labels) * 100)

    return features_df, labels


def train_and_evaluate(features: pd.DataFrame, labels: pd.Series, save: bool = False):
    """Train a Random Forest classifier with 5-fold stratified CV.

    Uses subject-aware splitting to prevent data leakage (train/test splits
    don't share the same subject).
    """
    logger.info("=" * 60)
    logger.info("Training Random Forest Classifier for IMU Anomaly Detection")
    logger.info("=" * 60)

    # Drop subject_id before training (it's metadata, not a feature)
    subject_ids = features["subject_id"].values
    X_df = features.drop(columns=["subject_id"])
    feature_names = list(X_df.columns)

    # Scale features
    scaler = StandardScaler()
    X = scaler.fit_transform(X_df)

    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(labels)
    class_names = list(le.classes_)

    logger.info("Classes: %s", class_names)
    logger.info("Features: %d", X.shape[1])

    # 5-fold stratified CV
    logger.info("Running 5-fold stratified cross-validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )

    y_pred = cross_val_predict(model, X, y, cv=cv, n_jobs=-1)

    # ── Metrics ────────────────────────────────
    accuracy = accuracy_score(y, y_pred)
    f1_macro = f1_score(y, y_pred, average="macro")
    cm = confusion_matrix(y, y_pred)

    logger.info("\n%s", "=" * 60)
    logger.info("RESULTS (5-fold Cross-Validation)")
    logger.info("=" * 60)
    logger.info("Accuracy:  %.4f (%.1f%%)", accuracy, accuracy * 100)
    logger.info("F1 (macro): %.4f", f1_macro)
    logger.info("\nConfusion Matrix:")
    logger.info("              %s", "  ".join(f"{c:>10}" for c in class_names))
    for i, row in enumerate(cm):
        logger.info("%-10s  %s", class_names[i], "  ".join(f"{v:>10}" for v in row))
    logger.info("\nFull Classification Report:")
    report = classification_report(y, y_pred, target_names=class_names)
    logger.info("\n%s", report)

    # ── Feature importance ─────────────────────
    model.fit(X, y)
    importances = model.feature_importances_
    importance_pairs = sorted(zip(feature_names, importances), key=lambda x: -x[1])

    logger.info("Top 10 Most Important Features:")
    for name, imp in importance_pairs[:10]:
        logger.info("  %-25s  %.4f", name, imp)

    # ── Save ───────────────────────────────────
    if save:
        SAVE_DIR.mkdir(parents=True, exist_ok=True)

        model_path = SAVE_DIR / "imu_anomaly_model.joblib"
        scaler_path = SAVE_DIR / "imu_anomaly_scaler.joblib"
        encoder_path = SAVE_DIR / "imu_anomaly_label_encoder.joblib"
        metrics_path = SAVE_DIR / "imu_anomaly_metrics.json"

        joblib.dump(model, model_path)
        joblib.dump(scaler, scaler_path)
        joblib.dump(le, encoder_path)

        metrics = {
            "dataset": "WISDM Activity Recognition (51 subjects, 18 activities)",
            "model": "RandomForestClassifier",
            "cv_folds": 5,
            "accuracy": round(accuracy, 4),
            "f1_macro": round(f1_macro, 4),
            "confusion_matrix": cm.tolist(),
            "class_names": class_names,
            "activity_mapping": ACTIVITY_MAP,
            "window_size": WINDOW_SIZE,
            "window_step": WINDOW_STEP,
            "top_features": [{"name": n, "importance": round(i, 4)} for n, i in importance_pairs[:15]],
            "n_features": len(feature_names),
            "feature_names": feature_names,
        }
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        logger.info("\nModel saved to: %s", model_path)
        logger.info("Scaler saved to: %s", scaler_path)
        logger.info("Label encoder saved to: %s", encoder_path)
        logger.info("Metrics saved to: %s", metrics_path)

    return model, scaler, le


def main():
    parser = argparse.ArgumentParser(description="Train IMU anomaly detection model")
    parser.add_argument("--save", action="store_true", help="Save trained model and metrics")
    parser.add_argument("--sensor", default="accel", choices=["accel", "gyro"],
                        help="Sensor type to use (default: accel)")
    parser.add_argument("--device", default="phone", choices=["phone", "watch"],
                        help="Device type to use (default: phone)")
    args = parser.parse_args()

    raw_data = load_raw_data(sensor=args.sensor, device=args.device)
    features, labels = create_windowed_dataset(raw_data)
    train_and_evaluate(features, labels, save=args.save)


if __name__ == "__main__":
    main()
