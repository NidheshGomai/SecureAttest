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

    args = parser.parse_args()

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
