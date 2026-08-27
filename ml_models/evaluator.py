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
        self.synthetic_model = None
        self.synthetic_metrics = None

        self.edge_classifier = None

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

        # Load Synthetic Tamper model
        synthetic_model_path = self.saved_dir / "synthetic_tamper_model.joblib"
        if synthetic_model_path.exists():
            try:
                self.synthetic_model = joblib.load(synthetic_model_path)
                with open(self.saved_dir / "synthetic_tamper_metrics.json") as f:
                    self.synthetic_metrics = json.load(f)
                logger.info("Loaded Synthetic Tamper Model (Accuracy: %.1f%%)", self.synthetic_metrics["test_accuracy"] * 100)
            except Exception as e:
                logger.warning("Could not load Synthetic Tamper model: %s", e)

        # Load Edge AI Classifier (lightweight decision tree for on-device inference)
        try:
            from ml_models.edge_classifier import EdgeClassifier
            edge = EdgeClassifier(tree_path=self.saved_dir / "edge_tree.json")
            if edge.loaded:
                self.edge_classifier = edge
                logger.info("Loaded Edge AI Classifier (Accuracy: %.1f%%, Depth: %d)",
                            edge.tree_accuracy * 100, edge.tree_depth)
        except Exception as e:
            logger.warning("Could not load Edge AI Classifier: %s", e)

    @property
    def is_imu_available(self) -> bool:
        return self.imu_model is not None

    @property
    def is_theft_available(self) -> bool:
        return self.theft_model is not None

    @property
    def is_synthetic_available(self) -> bool:
        return self.synthetic_model is not None

    @property
    def is_edge_available(self) -> bool:
        return self.edge_classifier is not None

    def predict_edge(self, reading_dict: dict) -> dict:
        """Predict tamper category using the Edge AI classifier.

        This mirrors the on-device ESP32 inference — a single decision tree
        with sub-millisecond latency and no heavy dependencies.

        Args:
            reading_dict: Dict with sensor reading keys (current_ma, voltage_v, etc.)

        Returns:
            Dict with class_id, class_name, confidence, inference_time_us,
            is_tampered, and offline_capable flags.
        """
        if not self.is_edge_available:
            raise ValueError("Edge AI Classifier is not loaded (run export_edge_model.py first)")
        return self.edge_classifier.classify_reading(reading_dict)

    def predict_reading_synthetic(self, reading_dict: dict) -> dict:
        """Predict tamper category for a single sensor reading using the synthetic ML model.

        Args:
            reading_dict: Dict with keys: current_ma, voltage_v, imu_accel_delta, imu_gyro_delta,
                          temperature_c, reed_switch, hash_ok, rf_flag

        Returns:
            Dict with prediction label, attack_type_id, and confidence.
        """
        if not self.is_synthetic_available:
            raise ValueError("Synthetic Tamper Model is not loaded")

        features = [
            "current_ma", "voltage_v", "imu_accel_delta", "imu_gyro_delta",
            "temperature_c", "reed_switch", "hash_ok", "rf_flag"
        ]
        # Build feature vector
        row = [
            reading_dict.get("current_ma", 200.0),
            reading_dict.get("voltage_v", 5.0),
            reading_dict.get("imu_accel_g", reading_dict.get("imu_accel_delta", 0.02)),
            reading_dict.get("imu_gyro_dps", reading_dict.get("imu_gyro_delta", 0.02)),
            reading_dict.get("temperature_c", 28.0) if reading_dict.get("temperature_c") is not None else 28.0,
            1 if reading_dict.get("reed_switch", True) else 0,
            1 if reading_dict.get("hash_ok", True) else 0,
            1 if reading_dict.get("rf_flag", False) else 0,
        ]

        df_row = pd.DataFrame([row], columns=features)
        pred_id = int(self.synthetic_model.predict(df_row)[0])
        probs = self.synthetic_model.predict_proba(df_row)[0]

        class_labels = self.synthetic_metrics["class_labels"]
        label_name = class_labels[pred_id] if pred_id < len(class_labels) else f"Class {pred_id}"
        confidence = int(np.max(probs) * 100)

        return {
            "attack_type_id": pred_id,
            "prediction": label_name,
            "confidence": confidence,
        }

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
