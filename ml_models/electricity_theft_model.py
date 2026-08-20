"""
SecureAttest — Electricity Theft Detection ML Model

Trains a Gradient Boosted Trees classifier on the SGCC electricity theft dataset
(42,372 customers, 1,034 daily readings, FLAG=0 normal, FLAG=1 theft).

Features engineered:
  - Rolling statistics (mean, std, min, max, range) over monthly windows
  - Rate of change / consumption delta patterns
  - Missing data ratio (theft often correlates with meter reading gaps)
  - Consumption irregularity metrics

Usage:
    python -m ml_models.electricity_theft_model          # Train + evaluate
    python -m ml_models.electricity_theft_model --save   # Train + save model

Output:
    ml_models/saved/electricity_theft_model.joblib
    ml_models/saved/electricity_theft_metrics.json
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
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
DATA_PATH = BASE_DIR / "datasets" / "Network Intrusion dataset(CIC-IDS- 2017)" / "data.csv"
SAVE_DIR = Path(__file__).resolve().parent / "saved"


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load and return the SGCC electricity theft dataset.

    Returns:
        (consumption_df, labels) where consumption_df has only the daily
        consumption columns and labels is the FLAG column.
    """
    logger.info("Loading SGCC electricity theft dataset from %s...", DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    logger.info("Loaded %d customers, %d columns", len(df), len(df.columns))

    labels = df["FLAG"].astype(int)
    consumption = df.drop(columns=["CONS_NO", "FLAG"])

    logger.info("Label distribution: Normal=%d (%.1f%%), Theft=%d (%.1f%%)",
                (labels == 0).sum(), (labels == 0).mean() * 100,
                (labels == 1).sum(), (labels == 1).mean() * 100)

    return consumption, labels


def engineer_features(consumption: pd.DataFrame) -> pd.DataFrame:
    """Extract statistical features from daily consumption time series.

    Features per customer:
      - Global stats: mean, std, min, max, range, median, skew, kurtosis
      - Missing data ratio (NaN days / total days)
      - Consumption variability: coefficient of variation, IQR
      - Monthly aggregates: mean consumption per ~30-day block (rolling windows)
      - Change patterns: mean/std of day-to-day differences
      - Zero-consumption days ratio
      - Max consecutive zero days
    """
    logger.info("Engineering features from %d daily readings...", consumption.shape[1])

    features = pd.DataFrame(index=consumption.index)

    # Convert to numpy for faster computation
    values = consumption.values.astype(np.float64)

    # ── Global statistics ──────────────────────
    features["mean"] = np.nanmean(values, axis=1)
    features["std"] = np.nanstd(values, axis=1)
    features["min"] = np.nanmin(values, axis=1)
    features["max"] = np.nanmax(values, axis=1)
    features["range"] = features["max"] - features["min"]
    features["median"] = np.nanmedian(values, axis=1)

    # Skewness and kurtosis (using pandas for convenience)
    features["skew"] = consumption.skew(axis=1)
    features["kurtosis"] = consumption.kurtosis(axis=1)

    # ── Missing data metrics ───────────────────
    features["missing_ratio"] = np.isnan(values).sum(axis=1) / values.shape[1]
    features["valid_days"] = (~np.isnan(values)).sum(axis=1)

    # ── Variability metrics ────────────────────
    # Coefficient of variation (std/mean) — high CV = irregular consumption
    features["cv"] = features["std"] / (features["mean"] + 1e-8)

    # IQR
    q75 = np.nanpercentile(values, 75, axis=1)
    q25 = np.nanpercentile(values, 25, axis=1)
    features["iqr"] = q75 - q25

    # ── Zero consumption metrics ───────────────
    zero_mask = (values == 0) | np.isnan(values)
    features["zero_ratio"] = zero_mask.sum(axis=1) / values.shape[1]

    # Max consecutive zeros/NaN (theft indicator)
    max_consec = np.zeros(len(values))
    for i in range(len(values)):
        row = zero_mask[i]
        current = 0
        max_run = 0
        for val in row:
            if val:
                current += 1
                max_run = max(max_run, current)
            else:
                current = 0
        max_consec[i] = max_run
    features["max_consecutive_zero"] = max_consec

    # ── Day-to-day change patterns ─────────────
    diffs = np.diff(values, axis=1)
    features["diff_mean"] = np.nanmean(diffs, axis=1)
    features["diff_std"] = np.nanstd(diffs, axis=1)
    features["diff_max"] = np.nanmax(np.abs(diffs), axis=1)

    # ── Monthly block statistics ───────────────
    # Split the ~1034 days into ~34 monthly blocks of 30 days each
    block_size = 30
    n_cols = values.shape[1]
    n_blocks = n_cols // block_size

    monthly_means = np.zeros((len(values), n_blocks))
    for b in range(n_blocks):
        start = b * block_size
        end = start + block_size
        monthly_means[:, b] = np.nanmean(values[:, start:end], axis=1)

    # Variability across months
    features["monthly_mean_std"] = np.nanstd(monthly_means, axis=1)
    features["monthly_mean_range"] = np.nanmax(monthly_means, axis=1) - np.nanmin(monthly_means, axis=1)

    # Trend: slope of monthly means (does consumption consistently drop?)
    x = np.arange(n_blocks)
    for i in range(len(values)):
        valid = ~np.isnan(monthly_means[i])
        if valid.sum() >= 2:
            slope = np.polyfit(x[valid], monthly_means[i][valid], 1)[0]
        else:
            slope = 0.0
        features.loc[features.index[i], "monthly_trend_slope"] = slope

    # ── Percentile features ────────────────────
    features["p10"] = np.nanpercentile(values, 10, axis=1)
    features["p90"] = np.nanpercentile(values, 90, axis=1)
    features["p90_p10_ratio"] = features["p90"] / (features["p10"] + 1e-8)

    # Replace any remaining NaN/inf with 0
    features = features.replace([np.inf, -np.inf], 0).fillna(0)

    logger.info("Engineered %d features per customer", features.shape[1])
    return features


def train_and_evaluate(features: pd.DataFrame, labels: pd.Series, save: bool = False):
    """Train a GBT classifier with 5-fold stratified cross-validation.

    Prints per-class precision, recall, F1, and confusion matrix.
    Optionally saves the model and metrics.
    """
    logger.info("=" * 60)
    logger.info("Training Gradient Boosted Trees Classifier")
    logger.info("=" * 60)

    # Scale features
    scaler = StandardScaler()
    X = scaler.fit_transform(features)
    y = labels.values

    # 5-fold stratified cross-validation
    logger.info("Running 5-fold stratified cross-validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    model = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        min_samples_split=20,
        min_samples_leaf=10,
        random_state=42,
    )

    # Cross-validated predictions
    y_pred = cross_val_predict(model, X, y, cv=cv, n_jobs=-1)

    # ── Metrics ────────────────────────────────
    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred, zero_division=0)
    recall = recall_score(y, y_pred, zero_division=0)
    f1 = f1_score(y, y_pred, zero_division=0)
    cm = confusion_matrix(y, y_pred)

    logger.info("\n%s", "=" * 60)
    logger.info("RESULTS (5-fold Cross-Validation)")
    logger.info("=" * 60)
    logger.info("Accuracy:  %.4f (%.1f%%)", accuracy, accuracy * 100)
    logger.info("Precision: %.4f (of predicted thefts, how many are real)", precision)
    logger.info("Recall:    %.4f (of real thefts, how many were caught)", recall)
    logger.info("F1 Score:  %.4f", f1)
    logger.info("\nConfusion Matrix:")
    logger.info("              Predicted Normal  Predicted Theft")
    logger.info("Actual Normal    %5d            %5d", cm[0][0], cm[0][1])
    logger.info("Actual Theft     %5d            %5d", cm[1][0], cm[1][1])
    logger.info("\nFull Classification Report:")
    report = classification_report(y, y_pred, target_names=["Normal", "Theft"])
    logger.info("\n%s", report)

    # ── Feature importance ─────────────────────
    # Train final model on all data for feature importance
    model.fit(X, y)
    importances = model.feature_importances_
    feature_names = list(features.columns)
    importance_pairs = sorted(zip(feature_names, importances), key=lambda x: -x[1])

    logger.info("Top 10 Most Important Features:")
    for name, imp in importance_pairs[:10]:
        logger.info("  %-25s  %.4f", name, imp)

    # ── Save ───────────────────────────────────
    if save:
        SAVE_DIR.mkdir(parents=True, exist_ok=True)

        model_path = SAVE_DIR / "electricity_theft_model.joblib"
        scaler_path = SAVE_DIR / "electricity_theft_scaler.joblib"
        metrics_path = SAVE_DIR / "electricity_theft_metrics.json"

        joblib.dump(model, model_path)
        joblib.dump(scaler, scaler_path)

        metrics = {
            "dataset": "SGCC Electricity Theft (42,372 customers)",
            "model": "GradientBoostingClassifier",
            "cv_folds": 5,
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "confusion_matrix": cm.tolist(),
            "top_features": [{"name": n, "importance": round(i, 4)} for n, i in importance_pairs[:15]],
            "n_features": features.shape[1],
            "feature_names": feature_names,
        }
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        logger.info("\nModel saved to: %s", model_path)
        logger.info("Scaler saved to: %s", scaler_path)
        logger.info("Metrics saved to: %s", metrics_path)

    return model, scaler


def main():
    parser = argparse.ArgumentParser(description="Train electricity theft detection model")
    parser.add_argument("--save", action="store_true", help="Save trained model and metrics")
    args = parser.parse_args()

    consumption, labels = load_data()
    features = engineer_features(consumption)
    train_and_evaluate(features, labels, save=args.save)


if __name__ == "__main__":
    main()
