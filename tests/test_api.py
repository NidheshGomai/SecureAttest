"""
SecureAttest — API Endpoint Tests

Tests FastAPI endpoints using TestClient, verifying:
  - Correct response shapes for regulator vs. private views
  - Manual reading injection + retrieval round-trip
  - Pagination and filtering
  - Error responses for missing data
"""

import sys
import os

import pytest
from fastapi.testclient import TestClient

# Add parent directory to path so we can import project modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from api import app


@pytest.fixture
def client(tmp_path):
    """Create a test client with a temporary database."""
    import api as api_module
    import config as config_module
    import database as db_module

    temp_db = str(tmp_path / "test_events.db")
    config_module.DATABASE_PATH = temp_db
    db_module.DATABASE_PATH = temp_db

    # Force a fresh database for the test API instance
    api_module.db = db_module.Database(temp_db)

    with TestClient(app) as c:
        yield c

    if api_module.db:
        api_module.db.close()
        api_module.db = None


# ─────────────────────────────────────────────
#  Test: Health check
# ─────────────────────────────────────────────
class TestHealthCheck:
    def test_health_returns_200(self, client):
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["service"] == "SecureAttest API"


# ─────────────────────────────────────────────
#  Test: Reading injection + retrieval
# ─────────────────────────────────────────────
class TestReadingInjection:
    SAMPLE_READING = {
        "device_id": "fuel_dispenser_001",
        "current_ma": 220.0,
        "imu_accel_g": 1.2,
        "imu_gyro_dps": 5.0,
        "voltage_v": 4.8,
        "reed_switch": True,
        "hash_ok": True,
        "rf_flag": False,
        "temperature_c": 30.0,
    }

    def test_inject_reading_returns_classification(self, client):
        response = client.post("/api/v1/readings", json=self.SAMPLE_READING)
        assert response.status_code == 200
        data = response.json()
        assert "event_id" in data
        assert "classification" in data
        assert data["classification"]["tampered"] is True
        assert data["classification"]["attack_type"] == "Rogue Component / Electrical Tampering"

    def test_injected_reading_appears_in_events(self, client):
        # Inject a reading
        client.post("/api/v1/readings", json=self.SAMPLE_READING)

        # Retrieve events
        response = client.get("/api/v1/events")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] >= 1
        assert len(data["events"]) >= 1

    def test_normal_reading_is_pass(self, client):
        normal_reading = {
            "device_id": "fuel_dispenser_001",
            "current_ma": 45.0,
            "imu_accel_g": 0.05,
            "imu_gyro_dps": 1.0,
            "voltage_v": 5.0,
            "reed_switch": True,
            "hash_ok": True,
            "rf_flag": False,
            "temperature_c": 30.0,
        }
        response = client.post("/api/v1/readings", json=normal_reading)
        data = response.json()
        assert data["classification"]["tampered"] is False
        assert data["classification"]["compliance_status"] == "PASSED"


# ─────────────────────────────────────────────
#  Test: Dual-view endpoints
# ─────────────────────────────────────────────
class TestDualView:
    SAMPLE_READING = {
        "device_id": "fuel_dispenser_001",
        "current_ma": 220.0,
        "imu_accel_g": 1.2,
        "imu_gyro_dps": 5.0,
        "voltage_v": 4.8,
        "reed_switch": True,
        "hash_ok": True,
        "rf_flag": False,
        "temperature_c": 30.0,
    }

    def test_compliance_view_excludes_raw_signals(self, client):
        """Regulator view should NOT include raw sensor data."""
        client.post("/api/v1/readings", json=self.SAMPLE_READING)

        response = client.get("/api/v1/compliance/fuel_dispenser_001")
        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 1
        event = data[0]
        # Regulator view should have these fields
        assert "device_id" in event
        assert "compliance_status" in event
        assert "attack_type" in event
        # Regulator view should NOT have these fields
        assert "raw_signals" not in event
        assert "triggered_rules" not in event
        assert "confidence" not in event

    def test_forensics_view_includes_full_detail(self, client):
        """Private view should include everything."""
        client.post("/api/v1/readings", json=self.SAMPLE_READING)

        response = client.get("/api/v1/forensics/fuel_dispenser_001")
        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 1
        event = data[0]
        # Full detail should be present
        assert "raw_signals" in event
        assert "triggered_rules" in event
        assert "confidence" in event
        assert "current_ma" in event["raw_signals"]


# ─────────────────────────────────────────────
#  Test: Error responses
# ─────────────────────────────────────────────
class TestErrorResponses:
    def test_status_404_for_unknown_device(self, client):
        response = client.get("/api/v1/status/nonexistent_device")
        assert response.status_code == 404

    def test_event_404_for_unknown_id(self, client):
        response = client.get("/api/v1/events/99999")
        assert response.status_code == 404

    def test_compliance_404_for_empty_device(self, client):
        response = client.get("/api/v1/compliance/nonexistent_device")
        assert response.status_code == 404


# ─────────────────────────────────────────────
#  Test: Pagination
# ─────────────────────────────────────────────
class TestPagination:
    def test_events_pagination(self, client):
        # Inject 5 readings with a unique device_id
        unique_device = "pagination_test_device"
        for _ in range(5):
            client.post("/api/v1/readings", json={
                "device_id": unique_device,
                "current_ma": 45.0,
                "imu_accel_g": 0.05,
                "imu_gyro_dps": 1.0,
                "voltage_v": 5.0,
                "reed_switch": True,
                "hash_ok": True,
                "rf_flag": False,
            })

        # Get first page (limit 2), filtered by device
        response = client.get(f"/api/v1/events?device_id={unique_device}&limit=2&offset=0")
        data = response.json()
        assert data["total"] == 5
        assert len(data["events"]) == 2
        assert data["limit"] == 2
        assert data["offset"] == 0

        # Get second page
        response = client.get(f"/api/v1/events?device_id={unique_device}&limit=2&offset=2")
        data = response.json()
        assert len(data["events"]) == 2


# ─────────────────────────────────────────────
#  Edge AI API Tests
# ─────────────────────────────────────────────
class TestEdgeAPI:
    """Tests for the Edge AI API endpoints."""

    def test_edge_classify_endpoint(self, client):
        """POST /api/v1/edge/classify returns edge classification."""
        reading = {
            "device_id": "fuel_dispenser_001",
            "current_ma": 220.0,
            "imu_accel_g": 1.2,
            "imu_gyro_dps": 5.0,
            "voltage_v": 4.6,
            "reed_switch": True,
            "hash_ok": True,
            "rf_flag": False,
        }
        response = client.post("/api/v1/edge/classify", json=reading)
        # Edge classifier may not be loaded in test env — accept 200 or 503
        if response.status_code == 200:
            data = response.json()
            assert "edge_ai" in data
            assert "full_classifier" in data
            assert "agreement" in data
            assert "class_name" in data["edge_ai"]
            assert "inference_time_us" in data["edge_ai"]
            assert data["edge_ai"]["offline_capable"] is True
        else:
            assert response.status_code == 503

    def test_edge_device_endpoint(self, client):
        """GET /api/v1/edge/{device_id} returns edge classification for latest event."""
        # First inject a reading
        client.post("/api/v1/readings", json={
            "device_id": "edge_test_device",
            "current_ma": 45.0,
            "imu_accel_g": 0.05,
            "imu_gyro_dps": 1.0,
            "voltage_v": 5.0,
            "reed_switch": True,
            "hash_ok": True,
            "rf_flag": False,
        })

        response = client.get("/api/v1/edge/edge_test_device")
        # Edge classifier may not be loaded in test env — accept 200 or 503
        if response.status_code == 200:
            data = response.json()
            assert data["device_id"] == "edge_test_device"
            assert "edge_ai" in data
            assert "backend_classification" in data
        else:
            assert response.status_code == 503
