"""
SecureAttest — Adaptive AI Self-Calibration Engine

Calculates dynamic, statistical baseline thresholds for any physical device
without manual threshold configuration.

Design decisions:
  1. Welford's Algorithm: Computes single-pass running mean (μ) and sample
     standard deviation (σ) across 5 continuous channels (current_ma, voltage_v,
     imu_accel_g, imu_gyro_dps, temperature_c).
  2. Statistical Threshold Derivation: Sets thresholds using μ + k*σ bounds.
  3. Online Drift Compensation (EMA): Applies Exponential Moving Average (α=0.005)
     to steady-state PASSED readings to adapt to gradual temperature/noise drifts.
  4. Thread-Safe Global Registry: Manages per-device calibration states and caches.
"""

import json
import logging
import math
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)

# Default calibration sample size
DEFAULT_CALIBRATION_SAMPLES = 30

# Continuous channels collected during calibration
CALIBRATION_CHANNELS = [
    "current_ma",
    "voltage_v",
    "imu_accel_g",
    "imu_gyro_dps",
    "temperature_c",
]


class CalibrationState(str, Enum):
    """Device calibration status."""
    UNCALIBRATED = "UNCALIBRATED"
    CALIBRATING = "CALIBRATING"
    CALIBRATED = "CALIBRATED"


@dataclass
class WelfordAccumulator:
    """Single-pass, numerically stable online algorithm for mean and variance."""
    count: int = 0
    mean: float = 0.0
    M2: float = 0.0

    def update(self, x: float) -> None:
        """Update running statistics with a new sample x."""
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.M2 += delta * delta2

    @property
    def variance(self) -> float:
        """Sample variance (n-1 degrees of freedom)."""
        return self.M2 / (self.count - 1) if self.count > 1 else 0.0

    @property
    def stdev(self) -> float:
        """Sample standard deviation."""
        return math.sqrt(self.variance)


@dataclass
class DeviceCalibratorState:
    """In-memory calibration state for a single device."""
    device_id: str
    state: CalibrationState = CalibrationState.UNCALIBRATED
    required_samples: int = DEFAULT_CALIBRATION_SAMPLES
    accumulators: dict[str, WelfordAccumulator] = field(default_factory=lambda: {
        ch: WelfordAccumulator() for ch in CALIBRATION_CHANNELS
    })
    learned_baseline: Optional[dict] = None

    def reset(self, required_samples: int = DEFAULT_CALIBRATION_SAMPLES) -> None:
        """Reset calibration data to start a fresh calibration cycle."""
        self.state = CalibrationState.CALIBRATING
        self.required_samples = required_samples
        self.accumulators = {ch: WelfordAccumulator() for ch in CALIBRATION_CHANNELS}
        self.learned_baseline = None


class AdaptiveCalibrator:
    """Thread-safe adaptive self-calibration manager for all devices."""

    def __init__(self):
        self._devices: dict[str, DeviceCalibratorState] = {}
        self._lock = threading.Lock()

    def get_state(self, device_id: str) -> DeviceCalibratorState:
        """Get or initialize device calibration state."""
        with self._lock:
            if device_id not in self._devices:
                self._devices[device_id] = DeviceCalibratorState(device_id=device_id)
            return self._devices[device_id]

    def set_learned_baseline(self, device_id: str, baseline: dict) -> None:
        """Set a pre-learned baseline (e.g. loaded from database on startup)."""
        dev_state = self.get_state(device_id)
        with self._lock:
            dev_state.learned_baseline = baseline
            dev_state.state = CalibrationState.CALIBRATED

    def feed_reading(self, reading_dict: dict, db=None) -> dict:
        """Ingest a sensor reading for calibration processing.

        Args:
            reading_dict: Dict with sensor keys (current_ma, voltage_v, etc.)
            db: Optional Database instance to persist learned baseline when completed.

        Returns:
            Dict describing calibration status, progress %, and baseline if completed.
        """
        device_id = reading_dict.get("device_id", "default_device")
        dev_state = self.get_state(device_id)

        with self._lock:
            # If device is UNCALIBRATED, automatically start calibration
            if dev_state.state == CalibrationState.UNCALIBRATED:
                dev_state.state = CalibrationState.CALIBRATING

            if dev_state.state == CalibrationState.CALIBRATING:
                # Accumulate stats for available continuous channels
                for ch in CALIBRATION_CHANNELS:
                    val = reading_dict.get(ch)
                    if val is not None:
                        dev_state.accumulators[ch].update(float(val))

                current_samples = dev_state.accumulators["current_ma"].count
                progress_pct = min(100, round((current_samples / dev_state.required_samples) * 100))

                if current_samples >= dev_state.required_samples:
                    # Calibration complete! Derive thresholds
                    baseline = self._derive_thresholds(dev_state.accumulators)
                    dev_state.learned_baseline = baseline
                    dev_state.state = CalibrationState.CALIBRATED

                    logger.info("Adaptive calibration COMPLETE for %s (%d samples)", device_id, current_samples)

                    # Persist to database if provided
                    if db:
                        try:
                            db.save_baseline(device_id, baseline)
                        except Exception as e:
                            logger.error("Failed to persist baseline to DB: %s", e)

                    return {
                        "device_id": device_id,
                        "status": "COMPLETED",
                        "state": CalibrationState.CALIBRATED.value,
                        "progress_pct": 100,
                        "samples_collected": current_samples,
                        "baseline": baseline,
                    }

                return {
                    "device_id": device_id,
                    "status": "IN_PROGRESS",
                    "state": CalibrationState.CALIBRATING.value,
                    "progress_pct": progress_pct,
                    "samples_collected": current_samples,
                    "required_samples": dev_state.required_samples,
                }

            # Device is CALIBRATED — return current active baseline
            return {
                "device_id": device_id,
                "status": "ACTIVE",
                "state": CalibrationState.CALIBRATED.value,
                "progress_pct": 100,
                "baseline": dev_state.learned_baseline,
            }

    def update_online_ema(self, reading_dict: dict, alpha: float = 0.005, db=None) -> None:
        """Update steady-state baseline using Exponential Moving Average for drift adaptation.

        Only call this for PASSED (non-tampered) readings to prevent adapting to tamper spikes!

        Args:
            reading_dict: Dict with sensor values.
            alpha: Learning rate (default 0.005 for smooth gradual adaptation).
            db: Optional Database instance to save updated baseline.
        """
        device_id = reading_dict.get("device_id", "default_device")
        dev_state = self.get_state(device_id)

        with self._lock:
            if dev_state.state != CalibrationState.CALIBRATED or not dev_state.learned_baseline:
                return

            bl = dev_state.learned_baseline

            # Gently drift baseline parameters
            if "current_ma" in reading_dict:
                curr = float(reading_dict["current_ma"])
                bl["current_baseline_ma"] = (1 - alpha) * bl["current_baseline_ma"] + alpha * curr

            if "voltage_v" in reading_dict:
                volt = float(reading_dict["voltage_v"])
                bl["voltage_baseline_v"] = (1 - alpha) * bl["voltage_baseline_v"] + alpha * volt

            if "temperature_c" in reading_dict and reading_dict["temperature_c"] is not None:
                temp = float(reading_dict["temperature_c"])
                bl["temperature_baseline_c"] = (1 - alpha) * bl["temperature_baseline_c"] + alpha * temp

            if db:
                try:
                    db.save_baseline(device_id, bl)
                except Exception as e:
                    logger.debug("EMA DB save error: %s", e)

    def trigger_recalibration(self, device_id: str, required_samples: int = DEFAULT_CALIBRATION_SAMPLES, db=None) -> dict:
        """Force recalibration of a device."""
        dev_state = self.get_state(device_id)
        with self._lock:
            dev_state.reset(required_samples=required_samples)
            if db:
                try:
                    db.delete_baseline(device_id)
                except Exception as e:
                    logger.debug("DB baseline delete error: %s", e)

        logger.info("Recalibration triggered for device %s (%d samples requested)", device_id, required_samples)
        return {
            "device_id": device_id,
            "status": "RECALIBRATION_STARTED",
            "state": CalibrationState.CALIBRATING.value,
            "required_samples": required_samples,
        }

    def _derive_thresholds(self, accumulators: dict[str, WelfordAccumulator]) -> dict:
        """Derive statistically sound tamper thresholds from accumulated means and standard deviations."""
        curr_acc = accumulators["current_ma"]
        volt_acc = accumulators["voltage_v"]
        imu_accel_acc = accumulators["imu_accel_g"]
        imu_gyro_acc = accumulators["imu_gyro_dps"]
        temp_acc = accumulators["temperature_c"]

        # Means
        curr_mean = curr_acc.mean if curr_acc.count > 0 else 50.0
        volt_mean = volt_acc.mean if volt_acc.count > 0 else 5.0
        accel_mean = imu_accel_acc.mean if imu_accel_acc.count > 0 else 0.05
        gyro_mean = imu_gyro_acc.mean if imu_gyro_acc.count > 0 else 1.0
        temp_mean = temp_acc.mean if temp_acc.count > 0 else 30.0

        # Standard deviations
        curr_std = curr_acc.stdev if curr_acc.count > 1 else 3.0
        volt_std = volt_acc.stdev if volt_acc.count > 1 else 0.05
        accel_std = imu_accel_acc.stdev if imu_accel_acc.count > 1 else 0.02
        gyro_std = imu_gyro_acc.stdev if imu_gyro_acc.count > 1 else 0.5
        temp_std = temp_acc.stdev if temp_acc.count > 1 else 0.5

        # ── Compute dynamic thresholds with safety floors ─────
        # Current spike threshold: mean + 3.5*std (min +30mA offset)
        current_spike_threshold = round(max(curr_mean + 3.5 * curr_std, curr_mean + 30.0), 2)

        # IMU vibration threshold: mean + 4.0*std (min 0.4g threshold)
        imu_vibration_threshold = round(max(accel_mean + 4.0 * accel_std, 0.4), 2)

        # IMU displacement threshold: mean + 2.5*std (min 0.2g threshold)
        imu_displacement_threshold = round(max(accel_mean + 2.5 * accel_std, 0.2), 2)

        # IMU gyro threshold: mean + 4.0*std (min 40 dps threshold)
        imu_gyro_threshold = round(max(gyro_mean + 4.0 * gyro_std, 40.0), 2)

        # Voltage deviation threshold: 3.0*std (min 0.4V threshold)
        voltage_dev_threshold = round(max(3.0 * volt_std, 0.4), 2)

        # Temp deviation threshold: 4.0*std (min 8.0°C threshold)
        temp_dev_threshold = round(max(4.0 * temp_std, 8.0), 2)

        return {
            "is_calibrated": True,
            "sample_count": curr_acc.count,
            "current_baseline_ma": round(curr_mean, 2),
            "current_spike_threshold_ma": current_spike_threshold,
            "voltage_baseline_v": round(volt_mean, 2),
            "voltage_deviation_threshold_v": voltage_dev_threshold,
            "imu_vibration_threshold_g": imu_vibration_threshold,
            "imu_displacement_threshold_g": imu_displacement_threshold,
            "imu_gyro_threshold_dps": imu_gyro_threshold,
            "temperature_baseline_c": round(temp_mean, 2),
            "temperature_deviation_threshold_c": temp_dev_threshold,
            "stats_summary": {
                "current_std": round(curr_std, 3),
                "voltage_std": round(volt_std, 3),
                "imu_accel_std": round(accel_std, 3),
                "imu_gyro_std": round(gyro_std, 3),
                "temperature_std": round(temp_std, 3),
            },
        }


# Global instance of the adaptive calibrator
global_calibrator = AdaptiveCalibrator()
