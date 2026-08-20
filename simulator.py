"""
SecureAttest — ESP32 Sensor Data Simulator

Generates realistic sensor JSON to stdout, simulating what the ESP32-S3
would send over UART. Supports multiple tamper modes for development
and testing without physical hardware.

Usage:
    python simulator.py                  # Default: random mode
    python simulator.py --mode normal    # Steady-state only
    python simulator.py --mode vibration_tamper  # Demo scenario
    python simulator.py --mode random --interval 0.3  # Fast random cycles

Output: JSON lines to stdout, one SensorReading per line.
"""

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone

import numpy as np

from config import SIMULATOR_DEVICE_ID, SIMULATOR_INTERVAL_SEC


# ─────────────────────────────────────────────
#  Baseline values (what "normal" looks like)
# ─────────────────────────────────────────────
NORMAL_BASELINE = {
    "current_ma": 45.0,
    "imu_accel_g": 0.05,
    "imu_gyro_dps": 1.0,
    "voltage_v": 5.0,
    "reed_switch": True,
    "hash_ok": True,
    "rf_flag": False,
    "temperature_c": 30.0,
}

# Gaussian noise std devs for realistic sensor jitter
NOISE = {
    "current_ma": 3.0,
    "imu_accel_g": 0.02,
    "imu_gyro_dps": 0.5,
    "voltage_v": 0.05,
    "temperature_c": 0.3,
}


def _add_noise(value: float, key: str) -> float:
    """Add realistic Gaussian sensor noise to a baseline value."""
    noise_std = NOISE.get(key, 0.0)
    return round(value + np.random.normal(0, noise_std), 3)


def generate_normal() -> dict:
    """Generate a normal steady-state sensor reading."""
    return {
        "device_id": SIMULATOR_DEVICE_ID,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "current_ma": _add_noise(NORMAL_BASELINE["current_ma"], "current_ma"),
        "imu_accel_g": abs(_add_noise(NORMAL_BASELINE["imu_accel_g"], "imu_accel_g")),
        "imu_gyro_dps": abs(_add_noise(NORMAL_BASELINE["imu_gyro_dps"], "imu_gyro_dps")),
        "voltage_v": _add_noise(NORMAL_BASELINE["voltage_v"], "voltage_v"),
        "reed_switch": True,
        "hash_ok": True,
        "rf_flag": False,
        "temperature_c": _add_noise(NORMAL_BASELINE["temperature_c"], "temperature_c"),
    }


def generate_enclosure_breach() -> dict:
    """Simulate reed switch / tamper loop opening."""
    reading = generate_normal()
    reading["reed_switch"] = False
    return reading


def generate_vibration_tamper() -> dict:
    """Simulate the demo scenario: hidden tamper switch activates motor.

    This fires TWO correlated signals:
    - INA226 current spike (motor draws extra current)
    - IMU vibration burst (motor physically shakes the enclosure)

    The classifier should treat these as one "Rogue Component" event.
    """
    reading = generate_normal()
    # Current spike from motor activation (well above 140mA threshold)
    reading["current_ma"] = _add_noise(220.0, "current_ma")
    # IMU vibration burst (well above 0.5g threshold)
    reading["imu_accel_g"] = round(abs(np.random.normal(1.2, 0.3)), 3)
    # Slight voltage dip from extra load
    reading["voltage_v"] = _add_noise(4.6, "voltage_v")
    return reading


def generate_movement() -> dict:
    """Simulate unauthorized movement / tilt without vibration."""
    reading = generate_normal()
    # Sustained tilt (above 0.3g displacement threshold but below 0.5g vibration)
    reading["imu_accel_g"] = round(abs(np.random.normal(0.4, 0.03)), 3)
    # Significant rotation
    reading["imu_gyro_dps"] = round(abs(np.random.normal(80.0, 10.0)), 3)
    return reading


def generate_firmware_tamper() -> dict:
    """Simulate firmware hash mismatch (reported once per boot)."""
    reading = generate_normal()
    reading["hash_ok"] = False
    return reading


def generate_wireless_tamper() -> dict:
    """Simulate unauthorized BLE/Wi-Fi signal detection."""
    reading = generate_normal()
    reading["rf_flag"] = True
    return reading


def generate_thermal_tamper() -> dict:
    """Simulate thermal anomaly (e.g., soldering rework)."""
    reading = generate_normal()
    # Temperature spike well above 10°C deviation threshold
    reading["temperature_c"] = round(np.random.normal(55.0, 3.0), 3)
    return reading


def generate_current_spike_only() -> dict:
    """Simulate current spike without vibration (single-signal tamper)."""
    reading = generate_normal()
    reading["current_ma"] = _add_noise(200.0, "current_ma")
    return reading


# ─────────────────────────────────────────────
#  Mode registry
# ─────────────────────────────────────────────
MODES = {
    "normal": generate_normal,
    "enclosure_breach": generate_enclosure_breach,
    "vibration_tamper": generate_vibration_tamper,
    "movement": generate_movement,
    "firmware": generate_firmware_tamper,
    "wireless": generate_wireless_tamper,
    "thermal": generate_thermal_tamper,
    "current_spike": generate_current_spike_only,
}

# For random mode: cycle through tamper scenarios with normal gaps
RANDOM_SCENARIO_SEQUENCE = [
    ("normal", 8),           # 8 normal readings
    ("enclosure_breach", 3), # 3 breach readings
    ("normal", 5),
    ("vibration_tamper", 4), # 4 vibration tamper readings
    ("normal", 6),
    ("firmware", 2),         # 2 firmware tamper readings
    ("normal", 5),
    ("wireless", 3),         # 3 wireless readings
    ("normal", 5),
    ("thermal", 4),          # 4 thermal readings
    ("normal", 5),
    ("movement", 4),         # 4 movement readings
    ("normal", 8),
    ("current_spike", 3),    # 3 single-signal current readings
    ("normal", 6),
]


def run_simulator(mode: str, interval: float, count: int | None = None):
    """Run the simulator, outputting JSON lines to stdout.

    Args:
        mode: One of the MODES keys, or 'random' for cycling scenarios.
        interval: Seconds between readings.
        count: Max number of readings (None = infinite).
    """
    reading_num = 0

    if mode == "random":
        # Cycle through the scenario sequence indefinitely
        while count is None or reading_num < count:
            for scenario_mode, num_readings in RANDOM_SCENARIO_SEQUENCE:
                generator = MODES[scenario_mode]
                for _ in range(num_readings):
                    if count is not None and reading_num >= count:
                        return
                    reading = generator()
                    line = json.dumps(reading)
                    sys.stdout.write(line + "\n")
                    sys.stdout.flush()
                    reading_num += 1
                    time.sleep(interval)
    else:
        generator = MODES[mode]
        while count is None or reading_num < count:
            reading = generator()
            line = json.dumps(reading)
            sys.stdout.write(line + "\n")
            sys.stdout.flush()
            reading_num += 1
            time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(
        description="SecureAttest ESP32 Sensor Data Simulator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Available modes: {', '.join(['random'] + list(MODES.keys()))}",
    )
    parser.add_argument(
        "--mode", "-m",
        choices=["random"] + list(MODES.keys()),
        default="random",
        help="Simulation mode (default: random)",
    )
    parser.add_argument(
        "--interval", "-i",
        type=float,
        default=SIMULATOR_INTERVAL_SEC,
        help=f"Seconds between readings (default: {SIMULATOR_INTERVAL_SEC})",
    )
    parser.add_argument(
        "--count", "-n",
        type=int,
        default=None,
        help="Number of readings to generate (default: infinite)",
    )
    args = parser.parse_args()

    print(f"# SecureAttest Simulator — mode={args.mode}, interval={args.interval}s", file=sys.stderr)
    print(f"# Device: {SIMULATOR_DEVICE_ID}", file=sys.stderr)
    print(f"# Output: JSON lines to stdout", file=sys.stderr)

    try:
        run_simulator(args.mode, args.interval, args.count)
    except KeyboardInterrupt:
        print("\n# Simulator stopped.", file=sys.stderr)
        sys.exit(0)


if __name__ == "__main__":
    main()
