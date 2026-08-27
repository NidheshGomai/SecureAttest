"""
SecureAttest — SQLite Database Layer

Schema, insert, and query helpers for tamper event storage.
Two tables:
  - events: classification results with full forensic detail
  - baselines: per-device baseline configs (future use)
"""

import json
import logging
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

from models import ClassificationResult, AttackType, ComplianceStatus
from config import DATABASE_PATH

logger = logging.getLogger(__name__)


class Database:
    """Thread-safe SQLite wrapper for SecureAttest event storage."""

    def __init__(self, db_path: Optional[Path | str] = None):
        if db_path is None:
            from config import DATABASE_PATH
            db_path = DATABASE_PATH
        self.db_path = str(db_path)
        self._local = threading.local()
        self._init_schema()

    def _get_conn(self) -> sqlite3.Connection:
        """Get a thread-local database connection."""
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(self.db_path)
            self._local.conn.row_factory = sqlite3.Row
            self._local.conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn.execute("PRAGMA foreign_keys=ON")
        return self._local.conn

    def _init_schema(self) -> None:
        """Create tables if they don't exist."""
        conn = self._get_conn()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS events (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id       TEXT NOT NULL,
                timestamp       TEXT NOT NULL,
                tampered        INTEGER NOT NULL,
                attack_type     TEXT NOT NULL,
                confidence      INTEGER NOT NULL,
                compliance_status TEXT NOT NULL,
                raw_signals     TEXT NOT NULL,
                triggered_rules TEXT NOT NULL,
                created_at      TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE INDEX IF NOT EXISTS idx_events_device_id
                ON events(device_id);

            CREATE INDEX IF NOT EXISTS idx_events_timestamp
                ON events(timestamp DESC);

            CREATE INDEX IF NOT EXISTS idx_events_tampered
                ON events(tampered);

            CREATE TABLE IF NOT EXISTS baselines (
                device_id       TEXT PRIMARY KEY,
                baseline_json   TEXT NOT NULL,
                updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
            );
        """)
        conn.commit()
        logger.info("Database initialized at %s", self.db_path)

    def insert_event(self, result: ClassificationResult) -> int:
        """Insert a classification result into the events table.

        Args:
            result: ClassificationResult from the classifier.

        Returns:
            The row ID of the inserted event.
        """
        conn = self._get_conn()
        cursor = conn.execute(
            """
            INSERT INTO events (
                device_id, timestamp, tampered, attack_type,
                confidence, compliance_status, raw_signals, triggered_rules
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.device_id,
                result.timestamp.isoformat(),
                1 if result.tampered else 0,
                result.attack_type.value,
                result.confidence,
                result.compliance_status.value,
                json.dumps(result.raw_signals),
                json.dumps(result.triggered_rules),
            ),
        )
        conn.commit()
        row_id = cursor.lastrowid
        logger.debug("Inserted event #%d for device %s", row_id, result.device_id)
        return row_id

    def _row_to_dict(self, row: sqlite3.Row) -> dict:
        """Convert a sqlite3.Row to a clean dict with parsed JSON fields."""
        d = dict(row)
        d["tampered"] = bool(d["tampered"])
        d["raw_signals"] = json.loads(d["raw_signals"])
        d["triggered_rules"] = json.loads(d["triggered_rules"])
        return d

    def get_events(
        self,
        device_id: Optional[str] = None,
        tampered_only: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict]:
        """Query events with optional filtering.

        Args:
            device_id: Filter by device (None = all devices).
            tampered_only: If True, return only tamper events.
            limit: Max results per page.
            offset: Pagination offset.

        Returns:
            List of event dicts, newest first.
        """
        conn = self._get_conn()
        conditions = []
        params = []

        if device_id:
            conditions.append("device_id = ?")
            params.append(device_id)
        if tampered_only:
            conditions.append("tampered = 1")

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        query = f"""
            SELECT * FROM events {where}
            ORDER BY timestamp DESC
            LIMIT ? OFFSET ?
        """
        params.extend([limit, offset])

        rows = conn.execute(query, params).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def get_event_by_id(self, event_id: int) -> Optional[dict]:
        """Get a single event by its ID.

        Args:
            event_id: The row ID.

        Returns:
            Event dict, or None if not found.
        """
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def get_latest_status(self, device_id: str) -> Optional[dict]:
        """Get the most recent event for a device.

        Args:
            device_id: Device identifier.

        Returns:
            Most recent event dict, or None.
        """
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM events WHERE device_id = ? ORDER BY timestamp DESC LIMIT 1",
            (device_id,),
        ).fetchone()
        return self._row_to_dict(row) if row else None

    def get_event_count(self, device_id: Optional[str] = None, tampered_only: bool = False) -> int:
        """Count total events, optionally filtered by device and tamper status."""
        conn = self._get_conn()
        conditions = []
        params = []
        if device_id:
            conditions.append("device_id = ?")
            params.append(device_id)
        if tampered_only:
            conditions.append("tampered = 1")
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        row = conn.execute(f"SELECT COUNT(*) as cnt FROM events {where}", params).fetchone()
        return row["cnt"]

    def get_tamper_summary(self, device_id: str) -> dict:
        """Get a summary of tamper events for a device.

        Returns:
            Dict with total_events, tamper_events, attack_type_counts, etc.
        """
        conn = self._get_conn()

        total = conn.execute(
            "SELECT COUNT(*) as cnt FROM events WHERE device_id = ?",
            (device_id,),
        ).fetchone()["cnt"]

        tampered = conn.execute(
            "SELECT COUNT(*) as cnt FROM events WHERE device_id = ? AND tampered = 1",
            (device_id,),
        ).fetchone()["cnt"]

        attack_types = conn.execute(
            """
            SELECT attack_type, COUNT(*) as cnt
            FROM events
            WHERE device_id = ? AND tampered = 1
            GROUP BY attack_type
            ORDER BY cnt DESC
            """,
            (device_id,),
        ).fetchall()

        return {
            "device_id": device_id,
            "total_events": total,
            "tamper_events": tampered,
            "normal_events": total - tampered,
            "tamper_rate_pct": round((tampered / total * 100) if total > 0 else 0, 1),
            "attack_type_counts": {row["attack_type"]: row["cnt"] for row in attack_types},
        }

    # ─────────────────────────────────────────────
    #  Baseline Configuration Storage
    # ─────────────────────────────────────────────
    def save_baseline(self, device_id: str, baseline_dict: dict) -> None:
        """Save or update a learned baseline configuration for a device.

        Args:
            device_id: Unique device identifier.
            baseline_dict: Dict containing learned thresholds and statistics.
        """
        conn = self._get_conn()
        conn.execute(
            """
            INSERT INTO baselines (device_id, baseline_json, updated_at)
            VALUES (?, ?, datetime('now'))
            ON CONFLICT(device_id) DO UPDATE SET
                baseline_json = excluded.baseline_json,
                updated_at = datetime('now')
            """,
            (device_id, json.dumps(baseline_dict)),
        )
        conn.commit()
        logger.info("Saved learned baseline to SQLite for device: %s", device_id)

    def get_baseline(self, device_id: str) -> Optional[dict]:
        """Load a learned baseline configuration for a device.

        Args:
            device_id: Device identifier.

        Returns:
            Dict containing learned baseline, or None if not found.
        """
        conn = self._get_conn()
        row = conn.execute(
            "SELECT baseline_json FROM baselines WHERE device_id = ?",
            (device_id,),
        ).fetchone()
        if row:
            try:
                return json.loads(row["baseline_json"])
            except Exception as e:
                logger.error("Error parsing baseline JSON for %s: %s", device_id, e)
        return None

    def delete_baseline(self, device_id: str) -> bool:
        """Delete a custom baseline for a device.

        Args:
            device_id: Device identifier.

        Returns:
            True if deleted, False if not found.
        """
        conn = self._get_conn()
        cursor = conn.execute("DELETE FROM baselines WHERE device_id = ?", (device_id,))
        conn.commit()
        return cursor.rowcount > 0

    def close(self) -> None:
        """Close the thread-local connection."""
        if hasattr(self._local, "conn") and self._local.conn:
            self._local.conn.close()
            self._local.conn = None
