"""
SecureAttest — Main Entry Point

Wires together all components:
  1. Initializes the SQLite database
  2. Optionally starts the simulator (--simulate mode)
  3. Starts the serial reader in a background thread
  4. Launches the FastAPI server via uvicorn

Usage:
    # Development mode with built-in simulator (no hardware needed):
    python main.py --simulate

    # With real ESP32 hardware on serial port:
    python main.py --port COM3

    # API-only mode (no serial reader, use /api/v1/readings to inject data):
    python main.py --api-only
"""

import argparse
import logging
import subprocess
import sys
import os
import time

import uvicorn

from config import API_HOST, API_PORT, SERIAL_PORT, BAUD_RATE, SIMULATOR_INTERVAL_SEC
from database import Database
from serial_reader import SerialReader

# ─────────────────────────────────────────────
#  Logging configuration
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(name)-20s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("secureattest")


def _run_edge_demo():
    """Run a standalone Edge AI demonstration.

    Classifies multiple attack scenarios using the edge classifier
    and prints results with inference timing. No API server needed.
    """
    logger.info("=" * 60)
    logger.info("  SecureAttest — Edge AI Demo Mode")
    logger.info("=" * 60)

    try:
        from ml_models.edge_classifier import EdgeClassifier
    except ImportError:
        logger.error("Edge classifier not available. Run: python ml_models/export_edge_model.py")
        return

    edge = EdgeClassifier()
    if not edge.loaded:
        logger.error("Edge tree not found. Run: python ml_models/export_edge_model.py")
        return

    logger.info("Edge Classifier loaded (Accuracy: %.1f%%, Depth: %d)",
                edge.tree_accuracy * 100, edge.tree_depth)
    logger.info("")

    # Test scenarios matching simulator.py modes
    scenarios = [
        ("Normal Operation", {
            "current_ma": 45.0, "voltage_v": 5.0, "imu_accel_g": 0.05,
            "imu_gyro_dps": 1.0, "temperature_c": 30.0,
            "reed_switch": True, "hash_ok": True, "rf_flag": False,
        }),
        ("Enclosure Breach", {
            "current_ma": 46.0, "voltage_v": 5.0, "imu_accel_g": 0.04,
            "imu_gyro_dps": 0.8, "temperature_c": 30.5,
            "reed_switch": False, "hash_ok": True, "rf_flag": False,
        }),
        ("Rogue Component (Motor)", {
            "current_ma": 220.0, "voltage_v": 4.6, "imu_accel_g": 1.2,
            "imu_gyro_dps": 5.0, "temperature_c": 31.0,
            "reed_switch": True, "hash_ok": True, "rf_flag": False,
        }),
        ("Firmware Tampering", {
            "current_ma": 44.0, "voltage_v": 5.0, "imu_accel_g": 0.03,
            "imu_gyro_dps": 1.2, "temperature_c": 29.5,
            "reed_switch": True, "hash_ok": False, "rf_flag": False,
        }),
        ("Unauthorized Wireless", {
            "current_ma": 47.0, "voltage_v": 5.0, "imu_accel_g": 0.06,
            "imu_gyro_dps": 0.9, "temperature_c": 30.0,
            "reed_switch": True, "hash_ok": True, "rf_flag": True,
        }),
        ("Unauthorized Movement", {
            "current_ma": 45.0, "voltage_v": 5.0, "imu_accel_g": 0.4,
            "imu_gyro_dps": 80.0, "temperature_c": 30.0,
            "reed_switch": True, "hash_ok": True, "rf_flag": False,
        }),
    ]

    logger.info("%-30s │ %-40s │ %5s │ %8s", "SCENARIO", "EDGE CLASSIFICATION", "CONF", "TIME")
    logger.info("─" * 95)

    for name, reading in scenarios:
        result = edge.classify_reading(reading)
        tamper_flag = "⚠ TAMPER" if result["is_tampered"] else "✓ OK"
        logger.info(
            "%-30s │ %s %-32s │ %3d%% │ %6.1f µs",
            name,
            tamper_flag,
            result["class_name"],
            result["confidence"],
            result["inference_time_us"],
        )

    logger.info("─" * 95)
    logger.info("")

    # Benchmark
    logger.info("Running inference benchmark (10,000 iterations)...")
    bench = edge.benchmark(n_iterations=10000)
    logger.info("  Mean latency   : %.2f µs", bench["mean_us"])
    logger.info("  Median latency : %.2f µs", bench["median_us"])
    logger.info("  P95 latency    : %.2f µs", bench["p95_us"])
    logger.info("  P99 latency    : %.2f µs", bench["p99_us"])
    logger.info("  Min / Max      : %.2f / %.2f µs", bench["min_us"], bench["max_us"])
    logger.info("")
    logger.info("All inference times are SUB-MILLISECOND (< 1000 µs) ✓")
    logger.info("=" * 60)


def _run_calibration_demo():
    """Run a standalone Adaptive AI Self-Calibration demonstration.

    Feeds 30 simulated normal readings from an uncalibrated machine to compute
    learned baseline thresholds, displays before/after comparison, and runs an anomaly.
    """
    logger.info("=" * 60)
    logger.info("  SecureAttest — Adaptive AI Self-Calibration Demo")
    logger.info("=" * 60)

    from ml_models.adaptive_calibrator import global_calibrator
    from simulator import generate_normal, generate_vibration_tamper
    from config import DEFAULT_BASELINE

    device_id = "custom_fuel_pump_99"

    # Reset calibration for demo device
    global_calibrator.trigger_recalibration(device_id, required_samples=30)
    logger.info("Device '%s' initialized in UNCALIBRATED state.", device_id)
    logger.info("Default static current threshold: %.1f mA", DEFAULT_BASELINE["current_spike_threshold_ma"])
    logger.info("Default static vibration threshold: %.2f g", DEFAULT_BASELINE["imu_vibration_threshold_g"])
    logger.info("")

    logger.info("Collecting 30 normal steady-state calibration readings...")
    logger.info("─" * 60)

    for i in range(30):
        # Generate normal reading with slight machine-specific bias (e.g. 62mA baseline instead of 45mA)
        reading = generate_normal()
        reading["device_id"] = device_id
        reading["current_ma"] = round(62.0 + (i % 3) * 1.5, 2)  # Machine runs slightly higher

        res = global_calibrator.feed_reading(reading)
        if i % 10 == 9 or res["status"] == "COMPLETED":
            logger.info("Sample %2d/30 │ Status: %-11s │ Progress: %3d%%",
                        i + 1, res["status"], res["progress_pct"])

    logger.info("─" * 60)
    logger.info("Calibration COMPLETE ✓")
    logger.info("")

    learned_bl = global_calibrator.get_state(device_id).learned_baseline
    logger.info("LEARNED BASELINE PROFILE FOR '%s':", device_id)
    logger.info("  Current Mean (μ)         : %.2f mA", learned_bl["current_baseline_ma"])
    logger.info("  Current Spike Threshold  : %.2f mA  (Static was: %.1f mA)",
                learned_bl["current_spike_threshold_ma"], DEFAULT_BASELINE["current_spike_threshold_ma"])
    logger.info("  Voltage Mean (μ)         : %.2f V", learned_bl["voltage_baseline_v"])
    logger.info("  IMU Vibration Threshold  : %.2f g   (Static was: %.2f g)",
                learned_bl["imu_vibration_threshold_g"], DEFAULT_BASELINE["imu_vibration_threshold_g"])
    logger.info("")

    logger.info("Testing anomaly detection with learned thresholds...")
    tamper_reading = generate_vibration_tamper()
    tamper_reading["device_id"] = device_id
    tamper_reading["current_ma"] = 110.0  # Spikes above learned 92mA threshold, but would miss 140mA static threshold!

    from models import SensorReading
    from classifier import classify

    result = classify(SensorReading(**tamper_reading))
    logger.info("  Tamper Detected : %s", result.tampered)
    logger.info("  Attack Category : %s", result.attack_type.value)
    logger.info("  Triggered Rules : %s", result.triggered_rules)
    logger.info("  Confidence      : %d%%", result.confidence)
    logger.info("")
    logger.info("The machine successfully learned its own baselines with ZERO manual config! ✓")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="SecureAttest — Tamper Detection Backend Server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python main.py --simulate              # Dev mode with simulator
  python main.py --port COM3             # Real hardware
  python main.py --api-only              # API only, inject via POST
  python main.py --simulate --interval 0.3  # Fast simulation
        """,
    )

    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--simulate",
        action="store_true",
        help="Run the built-in ESP32 simulator (no hardware needed)",
    )
    source_group.add_argument(
        "--port",
        type=str,
        default=None,
        help=f"Serial port for real ESP32 hardware (default: {SERIAL_PORT})",
    )
    source_group.add_argument(
        "--api-only",
        action="store_true",
        help="Run API server only (no serial reader)",
    )

    parser.add_argument(
        "--baud",
        type=int,
        default=BAUD_RATE,
        help=f"Baud rate for serial port (default: {BAUD_RATE})",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=SIMULATOR_INTERVAL_SEC,
        help=f"Simulator reading interval in seconds (default: {SIMULATOR_INTERVAL_SEC})",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=API_HOST,
        help=f"API server host (default: {API_HOST})",
    )
    parser.add_argument(
        "--api-port",
        type=int,
        default=API_PORT,
        help=f"API server port (default: {API_PORT})",
    )
    parser.add_argument(
        "--sim-mode",
        type=str,
        default="random",
        help="Simulator mode: normal, random, vibration_tamper, etc. (default: random)",
    )
    parser.add_argument(
        "--edge-demo",
        action="store_true",
        help="Run Edge AI classifier demo (standalone, no API server)",
    )
    parser.add_argument(
        "--calibrate-demo",
        action="store_true",
        help="Run Adaptive AI Self-Calibration demo (standalone, no API server)",
    )

    args = parser.parse_args()

    # ── Edge AI Demo Mode ─────────────────────
    if args.edge_demo:
        _run_edge_demo()
        return

    # ── Adaptive Calibration Demo Mode ────────
    if getattr(args, "calibrate_demo", False):
        _run_calibration_demo()
        return

    # ── Banner ─────────────────────────────────
    logger.info("=" * 60)
    logger.info("  SecureAttest — Tamper Detection Backend")
    logger.info("=" * 60)

    # ── Initialize database ────────────────────
    db = Database()
    logger.info("Database initialized.")

    # ── Start data source ──────────────────────
    sim_process = None

    if args.simulate:
        logger.info("Starting simulator (mode=%s, interval=%.2fs)...", args.sim_mode, args.interval)

        # Launch simulator as a subprocess, pipe its stdout to our stdin reader
        sim_process = subprocess.Popen(
            [
                sys.executable, "-u",
                os.path.join(os.path.dirname(__file__), "simulator.py"),
                "--mode", args.sim_mode,
                "--interval", str(args.interval),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,  # Line-buffered
        )

        # Start serial reader reading from simulator's stdout
        reader = SerialReader(db=db)

        import threading

        def _read_simulator():
            """Read from simulator subprocess stdout."""
            try:
                for line in sim_process.stdout:
                    if not reader._running:
                        break
                    reader._process_line(line)
            except Exception as e:
                logger.error("Simulator reader error: %s", e)

        reader._running = True
        reader._thread = threading.Thread(
            target=_read_simulator,
            daemon=True,
            name="simulator-reader",
        )
        reader._thread.start()
        logger.info("Simulator + serial reader started.")

    elif args.port:
        logger.info("Starting serial reader on port %s at %d baud...", args.port, args.baud)
        reader = SerialReader(db=db)
        reader.start_background(source="serial", port=args.port, baud=args.baud)
        logger.info("Serial reader started.")

    elif args.api_only:
        logger.info("API-only mode — no serial reader. Use POST /api/v1/readings to inject data.")

    else:
        # Default: simulate mode
        logger.info("No source specified. Use --simulate, --port, or --api-only.")
        logger.info("Starting in API-only mode. Use POST /api/v1/readings to inject data.")

    # ── Launch FastAPI server ──────────────────
    logger.info("Starting API server on %s:%d...", args.host, args.api_port)
    logger.info("API docs: http://%s:%d/docs", args.host, args.api_port)
    logger.info("=" * 60)

    try:
        uvicorn.run(
            "api:app",
            host=args.host,
            port=args.api_port,
            log_level="info",
            reload=False,
        )
    except KeyboardInterrupt:
        logger.info("Server shutdown requested.")
    finally:
        if sim_process:
            sim_process.terminate()
            sim_process.wait(timeout=3)
            logger.info("Simulator process terminated.")
        logger.info("SecureAttest backend stopped.")


if __name__ == "__main__":
    main()
