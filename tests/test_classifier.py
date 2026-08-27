"""
SecureAttest — Classifier Unit Tests

Tests each attack type, multi-sensor fusion, priority ordering,
edge cases, and normal operation.
"""

import sys
import os
from datetime import datetime, timezone

import pytest

# Add parent directory to path so we can import project modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models import SensorReading, AttackType, ComplianceStatus
from classifier import classify


# ─────────────────────────────────────────────
#  Helper: create a baseline "normal" reading
# ─────────────────────────────────────────────
def make_reading(**overrides) -> SensorReading:
    """Create a SensorReading with normal defaults, overriding specified fields."""
    defaults = {
        "device_id": "fuel_dispenser_001",
        "timestamp": datetime.now(timezone.utc),
        "current_ma": 45.0,
        "imu_accel_g": 0.05,
        "imu_gyro_dps": 1.0,
        "voltage_v": 5.0,
        "reed_switch": True,
        "hash_ok": True,
        "rf_flag": False,
        "temperature_c": 30.0,
    }
    defaults.update(overrides)
    return SensorReading(**defaults)


# ─────────────────────────────────────────────
#  Test: Normal operation
# ─────────────────────────────────────────────
class TestNormalOperation:
    def test_normal_reading_returns_no_tamper(self):
        reading = make_reading()
        result = classify(reading)
        assert result.tampered is False
        assert result.attack_type == AttackType.NORMAL
        assert result.compliance_status == ComplianceStatus.PASSED
        assert result.confidence == 100
        assert result.triggered_rules == []

    def test_normal_reading_preserves_device_id(self):
        reading = make_reading(device_id="test_device_xyz")
        result = classify(reading)
        assert result.device_id == "test_device_xyz"

    def test_normal_reading_includes_raw_signals(self):
        reading = make_reading()
        result = classify(reading)
        assert "current_ma" in result.raw_signals
        assert "reed_switch" in result.raw_signals


# ─────────────────────────────────────────────
#  Test: Enclosure Breach (Priority 1)
# ─────────────────────────────────────────────
class TestEnclosureBreach:
    def test_reed_switch_open_triggers_breach(self):
        reading = make_reading(reed_switch=False)
        result = classify(reading)
        assert result.tampered is True
        assert result.attack_type == AttackType.ENCLOSURE_BREACH
        assert result.compliance_status == ComplianceStatus.FAILED
        assert result.confidence >= 90

    def test_breach_has_highest_priority(self):
        """Enclosure breach should win over all other tamper types."""
        reading = make_reading(
            reed_switch=False,
            hash_ok=False,
            rf_flag=True,
            current_ma=300.0,
            imu_accel_g=2.0,
        )
        result = classify(reading)
        assert result.attack_type == AttackType.ENCLOSURE_BREACH
        # But all rules should still be recorded
        assert len(result.triggered_rules) > 1


# ─────────────────────────────────────────────
#  Test: Firmware Tampering (Priority 2)
# ─────────────────────────────────────────────
class TestFirmwareTampering:
    def test_hash_mismatch_triggers_firmware_tamper(self):
        reading = make_reading(hash_ok=False)
        result = classify(reading)
        assert result.tampered is True
        assert result.attack_type == AttackType.FIRMWARE_TAMPERING
        assert result.confidence >= 90


# ─────────────────────────────────────────────
#  Test: Unauthorized Wireless (Priority 3)
# ─────────────────────────────────────────────
class TestUnauthorizedWireless:
    def test_rf_flag_triggers_wireless_tamper(self):
        reading = make_reading(rf_flag=True)
        result = classify(reading)
        assert result.tampered is True
        assert result.attack_type == AttackType.UNAUTHORIZED_WIRELESS
        assert result.confidence >= 90


# ─────────────────────────────────────────────
#  Test: Rogue Component — Multi-sensor fusion (Priority 4)
# ─────────────────────────────────────────────
class TestRogueComponent:
    def test_current_spike_plus_vibration_is_single_event(self):
        """The demo scenario: INA226 spike + IMU vibration = one event."""
        reading = make_reading(current_ma=220.0, imu_accel_g=1.2)
        result = classify(reading)
        assert result.tampered is True
        assert result.attack_type == AttackType.ROGUE_COMPONENT
        assert result.confidence >= 90
        # Should be multi-sensor fusion, not two separate events
        assert any("multi-sensor" in r.lower() for r in result.triggered_rules)

    def test_current_spike_plus_voltage_deviation(self):
        reading = make_reading(current_ma=200.0, voltage_v=4.2)
        result = classify(reading)
        assert result.tampered is True
        assert result.attack_type == AttackType.ROGUE_COMPONENT
        assert result.confidence >= 90

    def test_current_spike_only_is_medium_confidence(self):
        reading = make_reading(current_ma=200.0)
        result = classify(reading)
        assert result.tampered is True
        assert result.attack_type == AttackType.ROGUE_COMPONENT
        assert result.confidence < 90  # Medium confidence for single signal

    def test_vibration_plus_voltage_deviation(self):
        reading = make_reading(imu_accel_g=1.0, voltage_v=4.2)
        result = classify(reading)
        assert result.tampered is True
        assert result.attack_type == AttackType.ROGUE_COMPONENT


# ─────────────────────────────────────────────
#  Test: Thermal Tampering (Priority 6)
# ─────────────────────────────────────────────
class TestThermalTampering:
    def test_temperature_spike_triggers_thermal(self):
        reading = make_reading(temperature_c=55.0)
        result = classify(reading)
        assert result.tampered is True
        assert result.attack_type == AttackType.THERMAL_TAMPERING

    def test_no_temperature_sensor_skips_thermal_check(self):
        reading = make_reading(temperature_c=None)
        result = classify(reading)
        # Should not trigger thermal tamper when sensor is absent
        assert result.attack_type != AttackType.THERMAL_TAMPERING


# ─────────────────────────────────────────────
#  Test: Unauthorized Movement (Priority 7)
# ─────────────────────────────────────────────
class TestUnauthorizedMovement:
    def test_sustained_tilt_without_vibration(self):
        """Tilt above displacement threshold but below vibration threshold."""
        reading = make_reading(imu_accel_g=0.4, imu_gyro_dps=80.0)
        result = classify(reading)
        assert result.tampered is True
        assert result.attack_type == AttackType.UNAUTHORIZED_MOVEMENT

    def test_rotation_only_triggers_movement(self):
        reading = make_reading(imu_gyro_dps=80.0)
        result = classify(reading)
        assert result.tampered is True
        assert result.attack_type == AttackType.UNAUTHORIZED_MOVEMENT


# ─────────────────────────────────────────────
#  Test: Priority ordering
# ─────────────────────────────────────────────
class TestPriorityOrdering:
    def test_firmware_beats_wireless(self):
        reading = make_reading(hash_ok=False, rf_flag=True)
        result = classify(reading)
        assert result.attack_type == AttackType.FIRMWARE_TAMPERING
        assert len(result.triggered_rules) == 2

    def test_wireless_beats_rogue_component(self):
        reading = make_reading(rf_flag=True, current_ma=300.0, imu_accel_g=2.0)
        result = classify(reading)
        assert result.attack_type == AttackType.UNAUTHORIZED_WIRELESS

    def test_all_rules_recorded_even_when_lower_priority(self):
        """All triggered rules should appear in triggered_rules list."""
        reading = make_reading(
            reed_switch=False,
            current_ma=300.0,
            imu_accel_g=2.0,
            temperature_c=60.0,
        )
        result = classify(reading)
        assert len(result.triggered_rules) >= 3


# ─────────────────────────────────────────────
#  Test: Edge cases
# ─────────────────────────────────────────────
class TestEdgeCases:
    def test_current_exactly_at_threshold_is_not_tamper(self):
        """Threshold is 140mA for fuel_dispenser_001. Exactly at = not above."""
        reading = make_reading(current_ma=140.0)
        result = classify(reading)
        assert result.attack_type == AttackType.NORMAL

    def test_current_just_above_threshold_is_tamper(self):
        reading = make_reading(current_ma=140.1)
        result = classify(reading)
        assert result.tampered is True

    def test_unknown_device_uses_default_baseline(self):
        """Unknown devices should fall back to DEFAULT_BASELINE."""
        reading = make_reading(device_id="unknown_device_999", current_ma=200.0)
        result = classify(reading)
        assert result.tampered is True
        assert result.device_id == "unknown_device_999"


# ─────────────────────────────────────────────
#  Edge AI Classifier Tests
# ─────────────────────────────────────────────
class TestEdgeClassifier:
    """Tests for the lightweight Edge AI classifier."""

    @pytest.fixture(autouse=True)
    def _load_edge(self):
        """Load the edge classifier, skip if not exported yet."""
        try:
            from ml_models.edge_classifier import EdgeClassifier
            self.edge = EdgeClassifier()
            if not self.edge.loaded:
                pytest.skip("Edge tree not exported yet (run export_edge_model.py)")
        except ImportError:
            pytest.skip("Edge classifier module not available")

    def test_edge_classifier_returns_valid_result(self):
        """Edge classifier returns all expected keys."""
        reading = {
            "current_ma": 45.0, "voltage_v": 5.0, "imu_accel_g": 0.05,
            "imu_gyro_dps": 1.0, "temperature_c": 30.0,
            "reed_switch": True, "hash_ok": True, "rf_flag": False,
        }
        result = self.edge.classify_reading(reading)
        assert "class_id" in result
        assert "class_name" in result
        assert "confidence" in result
        assert "is_tampered" in result
        assert "inference_time_us" in result
        assert "offline_capable" in result
        assert result["offline_capable"] is True

    def test_edge_classifier_detects_tamper(self):
        """Edge classifier detects at least one type of tamper."""
        # Rogue component: high current + high vibration
        tamper_reading = {
            "current_ma": 220.0, "voltage_v": 4.6, "imu_accel_g": 1.2,
            "imu_gyro_dps": 5.0, "temperature_c": 31.0,
            "reed_switch": True, "hash_ok": True, "rf_flag": False,
        }
        result = self.edge.classify_reading(tamper_reading)
        assert result["is_tampered"] is True
        assert result["class_id"] != 0

    def test_edge_classifier_inference_speed(self):
        """Edge classifier inference completes in sub-millisecond time."""
        import numpy as np
        features = np.array([45.0, 5.0, 0.05, 1.0, 30.0, 1.0, 1.0, 0.0], dtype=np.float32)
        result = self.edge.classify_raw(features)
        # Must be under 1000 microseconds (1 millisecond)
        assert result["inference_time_us"] < 1000.0, \
            f"Inference took {result['inference_time_us']} µs, expected < 1000 µs"

    def test_edge_classifier_benchmark(self):
        """Edge classifier benchmark shows sub-millisecond mean latency."""
        bench = self.edge.benchmark(n_iterations=1000)
        assert bench["mean_us"] < 1000.0, \
            f"Mean latency {bench['mean_us']} µs exceeds 1ms threshold"
        assert bench["median_us"] < 1000.0
        assert bench["iterations"] == 1000
