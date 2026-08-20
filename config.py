"""
SecureAttest — Configuration & Device Baselines

All thresholds, device-specific baselines, and system constants.
Baselines are stored as a config dict (not hardcoded in the classifier)
so the same logic generalizes to different device types.
"""

import os
from pathlib import Path

# ─────────────────────────────────────────────
#  System paths
# ─────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "events.db"

# ─────────────────────────────────────────────
#  Serial / UART settings
# ─────────────────────────────────────────────
SERIAL_PORT = os.environ.get("SA_SERIAL_PORT", "COM3")
BAUD_RATE = int(os.environ.get("SA_BAUD_RATE", "115200"))

# ─────────────────────────────────────────────
#  API server settings
# ─────────────────────────────────────────────
API_HOST = os.environ.get("SA_API_HOST", "0.0.0.0")
API_PORT = int(os.environ.get("SA_API_PORT", "8000"))

# ─────────────────────────────────────────────
#  Simulator settings
# ─────────────────────────────────────────────
SIMULATOR_INTERVAL_SEC = float(os.environ.get("SA_SIM_INTERVAL", "0.5"))
SIMULATOR_DEVICE_ID = "fuel_dispenser_001"

# ─────────────────────────────────────────────
#  Device baselines & thresholds
#
#  Each device type has its own baseline profile.
#  The classifier looks up thresholds by device_id.
#  Add new device types here as needed.
# ─────────────────────────────────────────────
DEFAULT_BASELINE = {
    # INA226 current sensor thresholds (milliamps)
    "current_baseline_ma": 50.0,
    "current_spike_threshold_ma": 150.0,

    # MPU6050 IMU thresholds
    "imu_vibration_threshold_g": 0.5,       # acceleration spike = vibration
    "imu_displacement_threshold_g": 0.3,    # sustained tilt/movement
    "imu_gyro_threshold_dps": 50.0,         # rotation speed

    # Voltage sensor thresholds
    "voltage_baseline_v": 5.0,
    "voltage_deviation_threshold_v": 0.5,

    # Temperature sensor thresholds
    "temperature_baseline_c": 30.0,
    "temperature_deviation_threshold_c": 10.0,
}

DEVICE_BASELINES: dict[str, dict] = {
    "fuel_dispenser_001": {
        **DEFAULT_BASELINE,
        # Override specific thresholds for the fuel dispenser demo:
        "current_baseline_ma": 45.0,
        "current_spike_threshold_ma": 140.0,
    },
    "electricity_meter_001": {
        **DEFAULT_BASELINE,
        "current_baseline_ma": 20.0,
        "current_spike_threshold_ma": 80.0,
        "temperature_baseline_c": 35.0,
    },
    "fare_meter_001": {
        **DEFAULT_BASELINE,
        "current_baseline_ma": 30.0,
        "current_spike_threshold_ma": 100.0,
    },
}


def get_baseline(device_id: str) -> dict:
    """Get the baseline configuration for a device.

    Falls back to DEFAULT_BASELINE if the device_id is not explicitly configured.
    """
    return DEVICE_BASELINES.get(device_id, DEFAULT_BASELINE)


# ─────────────────────────────────────────────
#  Confidence score constants
# ─────────────────────────────────────────────
CONFIDENCE_HIGH = 95      # Strong / multi-signal confirmation
CONFIDENCE_MEDIUM = 75    # Single strong signal
CONFIDENCE_LOW = 55       # Weak / borderline signal
