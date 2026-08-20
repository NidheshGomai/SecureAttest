"""
SecureAttest — ML Model Evaluator & Predictor

Loads saved machine learning models (IMU Anomaly Detection & Electricity Theft Detection)
and provides inference helpers for real-time sensor streams or consumption histories.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import joblib

logger = logging.getLogger(__name__)

SAVED_DIR = Path(__file__).resolve().parent / "saved"


class MLEvaluator:
    """Evaluator interface for SecureAttest trained machine learning models."""

    def __init__(self, saved_dir: Path | str = SAVED_DIR):
        self.saved_dir = Path(saved_dir)
        self.imu_model = None
        self.imu_scaler = None
        self.imu_encoder = None
        self.imu_metrics = None

        self.theft_model = None
        self.theft_scaler = None
        self.theft_metrics = None

        self._load_models()

    def _load_models(self):
        """Load trained models from disk if available."""
        # Load IMU model
        imu_model_path = self.saved_dir / "imu_anomaly_model.joblib"
        if imu_model_path.exists():
            try:
                self.imu_model = joblib.load(imu_model_path)
                self.imu_scaler = joblib.load(self.saved_dir / "imu_anomaly_scaler.joblib")
                self.imu_encoder = joblib.load(self.saved_dir / "imu_anomaly_label_encoder.joblib")
                with open(self.saved_dir / "imu_anomaly_metrics.json") as f:
                    self.imu_metrics = json.load(f)
                logger.info("Loaded IMU Anomaly Model (Accuracy: %.1f%%)", self.imu_metrics["accuracy"] * 100)
            except Exception as e:
                logger.warning("Could not load IMU model: %s", e)

        # Load Electricity Theft model
        theft_model_path = self.saved_dir / "electricity_theft_model.joblib"
        if theft_model_path.exists():
            try:
                self.theft_model = joblib.load(theft_model_path)
                self.theft_scaler = joblib.load(self.saved_dir / "electricity_theft_scaler.joblib")
                with open(self.saved_dir / "electricity_theft_metrics.json") as f:
                    self.theft_metrics = json.load(f)
                logger.info("Loaded Electricity Theft Model (Accuracy: %.1f%%)", self.theft_metrics["accuracy"] * 100)
            except Exception as e:
                logger.warning("Could not load Electricity Theft model: %s", e)

    @property
    def is_imu_available(self) -> bool:
        return self.imu_model is not None

    @property
    def is_theft_available(self) -> bool:
        return self.theft_model is not None

    def predict_imu_window(self, window_data: np.ndarray) -> dict:
        """Predict tamper state from a window of IMU xyz readings.

        Args:
            window_data: Array of shape (N, 3) representing xyz readings over time.

        Returns:
            Dict with predicted label, probabilities, and confidence score.
        """
        if not self.is_imu_available:
            raise ValueError("IMU Model is not loaded")

        from ml_models.imu_anomaly_model import extract_window_features

        features_dict = extract_window_features(window_data)

        # Create DataFrame with expected feature columns
        feature_names = self.imu_metrics["feature_names"]
        df_feat = pd.DataFrame([features_dict])[feature_names]

        X_scaled = self.imu_scaler.transform(df_feat)
        pred_idx = self.imu_model.predict(X_scaled)[0]
        probs = self.imu_model.predict_proba(X_scaled)[0]

        label = self.imu_encoder.inverse_transform([pred_idx])[0]
        confidence = int(np.max(probs) * 100)

        prob_dict = {
            cls_name: round(float(prob), 4)
            for cls_name, prob in zip(self.imu_encoder.classes_, probs)
        }

        return {
            "prediction": label,
            "confidence": confidence,
            "probabilities": prob_dict,
        }
