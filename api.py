"""
SecureAttest — FastAPI REST API

Dual-view API server:
  - Regulator endpoints: compliance-only (pass/fail + attack type, no raw data)
  - Private/owner endpoints: full forensic detail (sensor traces, rule breakdown)

Endpoints:
  GET  /api/v1/health                   — Server health check
  GET  /api/v1/status/{device_id}       — Latest status for a device
  GET  /api/v1/events                   — Paginated event history
  GET  /api/v1/events/{event_id}        — Single event detail
  GET  /api/v1/compliance/{device_id}   — Regulator view (pass/fail only)
  GET  /api/v1/forensics/{device_id}    — Private owner view (full detail)
  GET  /api/v1/summary/{device_id}      — Tamper event summary / statistics
  POST /api/v1/readings                 — Manual sensor reading injection (dev/test)
"""

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from models import SensorReading, ClassificationResult, RegulatorView, ForensicView
from classifier import classify
from database import Database

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
#  App & database initialization
# ─────────────────────────────────────────────

# Shared database instance
db: Optional[Database] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Modern lifespan handler for startup/shutdown."""
    global db
    db = Database()
    logger.info("SecureAttest API started.")
    yield
    if db:
        db.close()
    logger.info("SecureAttest API shut down.")


app = FastAPI(
    title="SecureAttest API",
    description="Tamper detection and compliance attestation API for weighing/measuring instruments.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# CORS — allow all origins for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_db() -> Database:
    """Get the database instance, raising 503 if not ready."""
    if db is None:
        raise HTTPException(status_code=503, detail="Database not initialized")
    return db


# ─────────────────────────────────────────────
#  Health check
# ─────────────────────────────────────────────
@app.get("/api/v1/health", tags=["System"])
def health_check():
    """Server health check."""
    return {
        "status": "healthy",
        "service": "SecureAttest API",
        "version": "1.0.0",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ─────────────────────────────────────────────
#  Device status
# ─────────────────────────────────────────────
@app.get("/api/v1/status/{device_id}", tags=["Status"])
def get_device_status(device_id: str):
    """Get the latest status for a specific device.

    Returns the most recent classification result, including
    tamper flag, attack type, and compliance status.
    """
    database = get_db()
    event = database.get_latest_status(device_id)
    if not event:
        raise HTTPException(status_code=404, detail=f"No events found for device: {device_id}")
    return event


# ─────────────────────────────────────────────
#  Event history
# ─────────────────────────────────────────────
@app.get("/api/v1/events", tags=["Events"])
def get_events(
    device_id: Optional[str] = Query(None, description="Filter by device ID"),
    tampered_only: bool = Query(False, description="Return only tamper events"),
    limit: int = Query(50, ge=1, le=500, description="Results per page"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
):
    """Get paginated event history with optional filtering."""
    database = get_db()
    events = database.get_events(
        device_id=device_id,
        tampered_only=tampered_only,
        limit=limit,
        offset=offset,
    )
    total = database.get_event_count(device_id=device_id, tampered_only=tampered_only)
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "events": events,
    }


@app.get("/api/v1/events/{event_id}", tags=["Events"])
def get_event_detail(event_id: int):
    """Get full detail for a single event by ID."""
    database = get_db()
    event = database.get_event_by_id(event_id)
    if not event:
        raise HTTPException(status_code=404, detail=f"Event not found: {event_id}")
    return event


# ─────────────────────────────────────────────
#  Dual-view endpoints
# ─────────────────────────────────────────────
@app.get("/api/v1/compliance/{device_id}", tags=["Regulator View"], response_model=list[RegulatorView])
def get_compliance_view(
    device_id: str,
    limit: int = Query(20, ge=1, le=100),
):
    """REGULATOR VIEW — Compliance-only information.

    Returns pass/fail + attack type ONLY. No raw sensor data,
    no forensic detail, no triggered rules. This endpoint is
    designed for regulatory inspectors who should not see the
    device owner's private operational data.
    """
    database = get_db()
    events = database.get_events(device_id=device_id, limit=limit)
    if not events:
        raise HTTPException(status_code=404, detail=f"No events found for device: {device_id}")

    return [
        RegulatorView(
            device_id=e["device_id"],
            timestamp=e["timestamp"],
            tampered=e["tampered"],
            attack_type=e["attack_type"],
            compliance_status=e["compliance_status"],
        )
        for e in events
    ]


@app.get("/api/v1/forensics/{device_id}", tags=["Private View"], response_model=list[ForensicView])
def get_forensics_view(
    device_id: str,
    limit: int = Query(20, ge=1, le=100),
):
    """PRIVATE/OWNER VIEW — Full forensic detail.

    Returns the complete sensor trace, confidence breakdown,
    and rule explanation. This endpoint is for device owners
    who need full diagnostic information.
    """
    database = get_db()
    events = database.get_events(device_id=device_id, limit=limit)
    if not events:
        raise HTTPException(status_code=404, detail=f"No events found for device: {device_id}")

    return [
        ForensicView(
            device_id=e["device_id"],
            timestamp=e["timestamp"],
            tampered=e["tampered"],
            attack_type=e["attack_type"],
            confidence=e["confidence"],
            compliance_status=e["compliance_status"],
            raw_signals=e["raw_signals"],
            triggered_rules=e["triggered_rules"],
        )
        for e in events
    ]


# ─────────────────────────────────────────────
#  Summary / statistics
# ─────────────────────────────────────────────
@app.get("/api/v1/summary/{device_id}", tags=["Summary"])
def get_device_summary(device_id: str):
    """Get a tamper event summary with attack type breakdowns."""
    database = get_db()
    summary = database.get_tamper_summary(device_id)
    if summary["total_events"] == 0:
        raise HTTPException(status_code=404, detail=f"No events found for device: {device_id}")
    return summary


# ─────────────────────────────────────────────
#  Manual reading injection (dev/test)
# ─────────────────────────────────────────────
@app.post("/api/v1/readings", tags=["Dev/Test"])
def inject_reading(reading: SensorReading):
    """Manually inject a sensor reading for testing.

    The reading is classified and stored just like data
    coming from the serial reader. Useful for API testing
    and dashboard development without the simulator.
    """
    database = get_db()
    result = classify(reading)
    event_id = database.insert_event(result)
    return {
        "event_id": event_id,
        "classification": result.model_dump(),
    }


# ─────────────────────────────────────────────
#  Edge AI endpoints
# ─────────────────────────────────────────────
@app.post("/api/v1/edge/classify", tags=["Edge AI"])
def edge_classify_reading(reading: SensorReading):
    """EDGE AI — Classify a sensor reading using the lightweight on-device model.

    Runs the exported decision tree (same logic as edge_model.h on ESP32)
    and returns the classification result with sub-millisecond inference time.
    Use this to demonstrate Edge AI capability from the API.
    """
    try:
        from ml_models.evaluator import MLEvaluator
        evaluator = MLEvaluator()
    except Exception:
        raise HTTPException(status_code=503, detail="ML models not available")

    if not evaluator.is_edge_available:
        raise HTTPException(
            status_code=503,
            detail="Edge AI classifier not loaded. Run: python ml_models/export_edge_model.py"
        )

    reading_dict = reading.model_dump()
    edge_result = evaluator.predict_edge(reading_dict)

    # Also run the full classifier for comparison
    full_result = classify(reading)

    return {
        "edge_ai": edge_result,
        "full_classifier": {
            "attack_type": full_result.attack_type.value,
            "confidence": full_result.confidence,
            "tampered": full_result.tampered,
        },
        "agreement": (
            edge_result["is_tampered"] == full_result.tampered
        ),
    }


@app.get("/api/v1/edge/{device_id}", tags=["Edge AI"])
def get_edge_status(device_id: str):
    """EDGE AI — Get the Edge AI classification for the latest reading of a device.

    Returns what the on-device ESP32 edge classifier would produce,
    including inference time in microseconds and offline capability flag.
    """
    database = get_db()
    event = database.get_latest_status(device_id)
    if not event:
        raise HTTPException(status_code=404, detail=f"No events found for device: {device_id}")

    try:
        from ml_models.evaluator import MLEvaluator
        evaluator = MLEvaluator()
    except Exception:
        raise HTTPException(status_code=503, detail="ML models not available")

    if not evaluator.is_edge_available:
        raise HTTPException(
            status_code=503,
            detail="Edge AI classifier not loaded. Run: python ml_models/export_edge_model.py"
        )

    # Run edge classifier on the raw signals from the latest event
    raw_signals = event.get("raw_signals", {})
    edge_result = evaluator.predict_edge(raw_signals)

    return {
        "device_id": device_id,
        "timestamp": event.get("timestamp"),
        "edge_ai": edge_result,
        "backend_classification": {
            "attack_type": event.get("attack_type"),
            "confidence": event.get("confidence"),
            "tampered": event.get("tampered"),
        },
    }


# ─────────────────────────────────────────────
#  Adaptive AI Self-Calibration Endpoints
# ─────────────────────────────────────────────
@app.get("/api/v1/calibration/{device_id}", tags=["Adaptive Calibration"])
def get_calibration_status(device_id: str):
    """ADAPTIVE CALIBRATION — Get calibration status and learned baselines for a device.

    Returns the current calibration state (UNCALIBRATED, CALIBRATING, CALIBRATED),
    progress percentage, sample counts, and the dynamically learned baseline thresholds.
    """
    from ml_models.adaptive_calibrator import global_calibrator
    database = get_db()

    dev_state = global_calibrator.get_state(device_id)

    # If in-memory state has no learned baseline, check SQLite
    if not dev_state.learned_baseline:
        saved_bl = database.get_baseline(device_id)
        if saved_bl:
            global_calibrator.set_learned_baseline(device_id, saved_bl)

    active_baseline = global_calibrator.get_state(device_id).learned_baseline
    static_baseline = database.get_baseline(device_id) or active_baseline
    from config import get_baseline

    return {
        "device_id": device_id,
        "state": dev_state.state.value,
        "is_calibrated": dev_state.state.value == "CALIBRATED",
        "learned_baseline": active_baseline or static_baseline,
        "static_fallback_baseline": get_baseline(device_id),
    }


@app.post("/api/v1/calibration/recalibrate/{device_id}", tags=["Adaptive Calibration"])
def trigger_recalibration(
    device_id: str,
    required_samples: int = Query(30, ge=10, le=500, description="Number of calibration samples"),
):
    """ADAPTIVE CALIBRATION — Force-recalibrate a device.

    Resets the device's baseline state and starts a fresh sample collection phase
    over the next N readings. Previous custom baseline in SQLite is cleared.
    """
    from ml_models.adaptive_calibrator import global_calibrator
    database = get_db()

    res = global_calibrator.trigger_recalibration(
        device_id=device_id,
        required_samples=required_samples,
        db=database,
    )
    return res


@app.delete("/api/v1/calibration/{device_id}", tags=["Adaptive Calibration"])
def delete_learned_calibration(device_id: str):
    """ADAPTIVE CALIBRATION — Delete a device's custom learned baseline.

    Removes the custom profile from SQLite and resets the device state,
    reverting the classifier back to static default baselines.
    """
    from ml_models.adaptive_calibrator import global_calibrator
    database = get_db()

    deleted = database.delete_baseline(device_id)
    dev_state = global_calibrator.get_state(device_id)
    dev_state.learned_baseline = None
    dev_state.state = "UNCALIBRATED"

    return {
        "device_id": device_id,
        "deleted": deleted,
        "message": "Custom baseline deleted. Device reverted to default baselines.",
    }
