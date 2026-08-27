"""
SecureAttest — Adaptive AI Self-Calibration Unit Tests

Tests Welford's accumulator math, calibration sample accumulation,
dynamic threshold calculations, SQLite persistence, online EMA drift update,
and REST API calibration endpoints.
"""

import math
import os
import sys
import pytest

# Add parent directory to sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ml_models.adaptive_calibrator import (
    WelfordAccumulator,
    AdaptiveCalibrator,
    CalibrationState,
    global_calibrator,
)
from database import Database
from config import DEFAULT_BASELINE


class TestWelfordAccumulator:
    """Tests for single-pass online mean and variance calculations."""

    def test_welford_empty(self):
        acc = WelfordAccumulator()
        assert acc.count == 0
        assert acc.mean == 0.0
        assert acc.variance == 0.0
        assert acc.stdev == 0.0

    def test_welford_single_value(self):
        acc = WelfordAccumulator()
        acc.update(45.0)
        assert acc.count == 1
        assert acc.mean == 45.0
        assert acc.variance == 0.0
        assert acc.stdev == 0.0

    def test_welford_known_series(self):
        """Compare Welford accumulator results against analytical values for [10, 20, 30, 40, 50]."""
        values = [10.0, 20.0, 30.0, 40.0, 50.0]
        acc = WelfordAccumulator()
        for v in values:
            acc.update(v)

        assert acc.count == 5
        assert acc.mean == 30.0
        # Population variance = 200, sample variance (n-1) = 250
        assert acc.variance == 250.0
        assert math.isclose(acc.stdev, math.sqrt(250.0), abs_tol=1e-5)


class TestAdaptiveCalibrator:
    """Tests for baseline threshold derivation and calibration workflow."""

    def test_calibration_lifecycle(self, tmp_path):
        db_file = tmp_path / "test_cal.db"
        db = Database(db_file)
        calibrator = AdaptiveCalibrator()

        device_id = "test_dispenser_01"

        # Initial state should be UNCALIBRATED or CALIBRATING upon first reading
        state = calibrator.get_state(device_id)
        assert state.state == CalibrationState.UNCALIBRATED

        # Feed 29 readings (required: 30)
        for i in range(29):
            reading = {
                "device_id": device_id,
                "current_ma": 50.0 + (i % 2),
                "voltage_v": 5.0,
                "imu_accel_g": 0.05,
                "imu_gyro_dps": 1.0,
                "temperature_c": 30.0,
            }
            res = calibrator.feed_reading(reading, db=db)
            assert res["status"] == "IN_PROGRESS"
            assert res["progress_pct"] < 100

        # Feed 30th reading -> completes calibration
        final_reading = {
            "device_id": device_id,
            "current_ma": 50.0,
            "voltage_v": 5.0,
            "imu_accel_g": 0.05,
            "imu_gyro_dps": 1.0,
            "temperature_c": 30.0,
        }
        res = calibrator.feed_reading(final_reading, db=db)
        assert res["status"] == "COMPLETED"
        assert res["progress_pct"] == 100
        assert "baseline" in res
        bl = res["baseline"]
        assert bl["is_calibrated"] is True
        assert bl["current_baseline_ma"] == 50.47 or math.isclose(bl["current_baseline_ma"], 50.5, abs_tol=1.0)

        # Database should now contain saved baseline
        db_bl = db.get_baseline(device_id)
        assert db_bl is not None
        assert db_bl["is_calibrated"] is True

    def test_ema_drift_adaptation(self):
        calibrator = AdaptiveCalibrator()
        device_id = "ema_test_pump"

        # Complete a calibration cycle
        for i in range(30):
            calibrator.feed_reading({
                "device_id": device_id,
                "current_ma": 50.0,
                "voltage_v": 5.0,
                "imu_accel_g": 0.05,
                "imu_gyro_dps": 1.0,
                "temperature_c": 30.0,
            })

        initial_bl = calibrator.get_state(device_id).learned_baseline["current_baseline_ma"]

        # Feed a slightly higher reading via EMA drift
        calibrator.update_online_ema({
            "device_id": device_id,
            "current_ma": 60.0,
            "voltage_v": 5.0,
            "temperature_c": 30.0,
        }, alpha=0.1)

        new_bl = calibrator.get_state(device_id).learned_baseline["current_baseline_ma"]
        assert new_bl > initial_bl  # Baseline drifted slightly upwards


@pytest.fixture
def client(tmp_path):
    """Create a test client with a temporary database."""
    from fastapi.testclient import TestClient
    from api import app
    import api as api_module
    import config as config_module
    import database as db_module

    temp_db = str(tmp_path / "test_cal_api.db")
    config_module.DATABASE_PATH = temp_db
    db_module.DATABASE_PATH = temp_db

    api_module.db = db_module.Database(temp_db)

    with TestClient(app) as c:
        yield c

    if api_module.db:
        api_module.db.close()
        api_module.db = None


class TestCalibrationAPI:
    """Tests for REST API calibration endpoints."""

    def test_get_calibration_endpoint(self, client):
        response = client.get("/api/v1/calibration/fuel_dispenser_001")
        assert response.status_code == 200
        data = response.json()
        assert data["device_id"] == "fuel_dispenser_001"
        assert "state" in data
        assert "is_calibrated" in data

    def test_recalibrate_endpoint(self, client):
        response = client.post("/api/v1/calibration/recalibrate/test_device_recal?required_samples=15")
        assert response.status_code == 200
        data = response.json()
        assert data["device_id"] == "test_device_recal"
        assert data["status"] == "RECALIBRATION_STARTED"
        assert data["required_samples"] == 15

    def test_delete_calibration_endpoint(self, client):
        response = client.delete("/api/v1/calibration/test_device_recal")
        assert response.status_code == 200
        data = response.json()
        assert data["device_id"] == "test_device_recal"
        assert "deleted" in data
