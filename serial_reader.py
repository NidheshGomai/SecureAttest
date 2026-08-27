"""
SecureAttest — Serial Reader

Reads JSON sensor data from either:
  - A real serial port (pyserial) when ESP32 hardware is connected
  - stdin pipe for development with the simulator

Each JSON line is parsed into a SensorReading, classified, and stored.

Usage:
    # With simulator (pipe mode):
    python simulator.py | python serial_reader.py --stdin

    # With real hardware:
    python serial_reader.py --port COM3 --baud 115200
"""

import json
import logging
import sys
import threading
from typing import Callable

from models import SensorReading
from classifier import classify
from database import Database
from config import SERIAL_PORT, BAUD_RATE

logger = logging.getLogger(__name__)


class SerialReader:
    """Reads sensor data from serial port or stdin and processes it."""

    def __init__(self, db: Database, on_event: Callable | None = None):
        """Initialize the serial reader.

        Args:
            db: Database instance for storing classification results.
            on_event: Optional callback fired after each classification.
                      Receives the ClassificationResult as argument.
        """
        self.db = db
        self.on_event = on_event
        self._running = False
        self._thread: threading.Thread | None = None

    def _process_line(self, line: str) -> None:
        """Parse a JSON line, classify it, and store the result."""
        line = line.strip()
        if not line or line.startswith("#"):
            return  # Skip empty lines and comments

        try:
            data = json.loads(line)
            reading = SensorReading(**data)
        except (json.JSONDecodeError, Exception) as e:
            logger.error("Failed to parse sensor reading: %s — line: %s", e, line[:100])
            return

        # Feed reading into Adaptive AI Self-Calibrator
        try:
            from ml_models.adaptive_calibrator import global_calibrator
            global_calibrator.feed_reading(data, db=self.db)
        except Exception as e:
            logger.debug("Calibrator feed error: %s", e)

        # Classify the reading using active learned or static baseline
        result = classify(reading)

        # If operation is PASSED (non-tampered), update baseline via EMA drift adaptation
        if not result.tampered:
            try:
                from ml_models.adaptive_calibrator import global_calibrator
                global_calibrator.update_online_ema(data, db=self.db)
            except Exception as e:
                logger.debug("EMA update error: %s", e)

        # Store in database
        self.db.insert_event(result)

        # Fire optional callback (e.g., for real-time WebSocket push)
        if self.on_event:
            try:
                self.on_event(result)
            except Exception as e:
                logger.error("on_event callback failed: %s", e)

    def read_from_stdin(self) -> None:
        """Read JSON lines from stdin (for piped simulator input)."""
        logger.info("Reading sensor data from stdin...")
        self._running = True
        try:
            for line in sys.stdin:
                if not self._running:
                    break
                self._process_line(line)
        except KeyboardInterrupt:
            logger.info("Stdin reader stopped by user.")
        finally:
            self._running = False

    def read_from_serial(self, port: str = SERIAL_PORT, baud: int = BAUD_RATE) -> None:
        """Read JSON lines from a serial port (for real ESP32 hardware).

        Args:
            port: Serial port name (e.g., 'COM3' on Windows).
            baud: Baud rate (default: 115200).
        """
        try:
            import serial
        except ImportError:
            logger.error("pyserial not installed. Run: pip install pyserial")
            raise

        logger.info("Opening serial port %s at %d baud...", port, baud)
        self._running = True

        try:
            with serial.Serial(port, baud, timeout=1) as ser:
                logger.info("Serial port %s opened successfully.", port)
                while self._running:
                    raw = ser.readline()
                    if raw:
                        try:
                            line = raw.decode("utf-8", errors="replace")
                            self._process_line(line)
                        except Exception as e:
                            logger.error("Error decoding serial data: %s", e)
        except serial.SerialException as e:
            logger.error("Serial port error: %s", e)
            raise
        finally:
            self._running = False

    def start_background(self, source: str = "stdin", port: str = SERIAL_PORT, baud: int = BAUD_RATE) -> None:
        """Start reading in a background thread.

        Args:
            source: 'stdin' or 'serial'
            port: Serial port (only used if source='serial')
            baud: Baud rate (only used if source='serial')
        """
        if source == "stdin":
            target = self.read_from_stdin
            kwargs = {}
        else:
            target = self.read_from_serial
            kwargs = {"port": port, "baud": baud}

        self._thread = threading.Thread(
            target=target,
            kwargs=kwargs,
            daemon=True,
            name="serial-reader",
        )
        self._thread.start()
        logger.info("Serial reader started in background thread (source=%s)", source)

    def stop(self) -> None:
        """Stop the reader."""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        logger.info("Serial reader stopped.")
