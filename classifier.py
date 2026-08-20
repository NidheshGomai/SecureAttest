"""
SecureAttest — Rule-Based Tamper Classification Engine

Priority-ordered rule-based classifier that takes a SensorReading and outputs
a ClassificationResult with attack type, confidence, and explainability.

Design decisions:
  1. Rules are evaluated in priority order (enclosure breach > firmware >
     RF > multi-sensor electrical > thermal > movement > normal).
  2. Multi-sensor fusion: correlated INA226 current spike + IMU vibration
     within the same reading = one "Rogue Component" event at high confidence.
  3. Returns 'triggered_rules' list for dashboard explainability.
  4. Thresholds come from config.py (per-device baselines), not hardcoded here.
"""

import logging
from dataclasses import dataclass

from models import (
    AttackType,
    ClassificationResult,
    ComplianceStatus,
    SensorReading,
)
from config import get_baseline, CONFIDENCE_HIGH, CONFIDENCE_MEDIUM, CONFIDENCE_LOW

try:
    from ml_models.evaluator import MLEvaluator
    ml_evaluator = MLEvaluator()
except Exception as e:
    ml_evaluator = None

logger = logging.getLogger(__name__)


@dataclass
class _RuleHit:
    """Internal representation of a single rule evaluation result."""
    rule_name: str
    attack_type: AttackType
    confidence: int
    priority: int  # lower = higher priority


def classify(reading: SensorReading) -> ClassificationResult:
    """Classify a single sensor reading into a tamper category.

    Evaluates all rules, collects hits, and returns the highest-priority
    classification. If multiple rules fire, they are all recorded in
    'triggered_rules' for forensic transparency, but the attack_type
    and confidence come from the highest-priority hit.

    Args:
        reading: A validated SensorReading from the ESP32 or simulator.

    Returns:
        ClassificationResult with tampered flag, attack type, confidence,
        compliance status, raw signals, and triggered rule names.
    """
    baseline = get_baseline(reading.device_id)
    hits: list[_RuleHit] = []

    # ── Rule 1: Enclosure Breach (Priority 1) ──────────────────────
    # Reed switch / tamper loop opened = seal broken
    if not reading.reed_switch:
        hits.append(_RuleHit(
            rule_name="Reed switch / tamper loop OPEN",
            attack_type=AttackType.ENCLOSURE_BREACH,
            confidence=CONFIDENCE_HIGH,
            priority=1,
        ))

    # ── Rule 2: Firmware Tampering (Priority 2) ────────────────────
    # Boot-time hash mismatch
    if not reading.hash_ok:
        hits.append(_RuleHit(
            rule_name="Firmware hash mismatch",
            attack_type=AttackType.FIRMWARE_TAMPERING,
            confidence=CONFIDENCE_HIGH,
            priority=2,
        ))

    # ── Rule 3: Unauthorized Wireless Signal (Priority 3) ─────────
    # ESP32-S3 #2 scanner detected rogue BLE/Wi-Fi
    if reading.rf_flag:
        hits.append(_RuleHit(
            rule_name="Unauthorized BLE/Wi-Fi signal detected",
            attack_type=AttackType.UNAUTHORIZED_WIRELESS,
            confidence=CONFIDENCE_HIGH,
            priority=3,
        ))

    # ── Rule 4: Multi-Sensor Fusion — Rogue Component (Priority 4) ─
    # INA226 current spike AND IMU vibration burst = strong evidence
    # of inserted rogue component (e.g., hidden motor/chip)
    current_spike = reading.current_ma > baseline["current_spike_threshold_ma"]
    imu_vibration = reading.imu_accel_g > baseline["imu_vibration_threshold_g"]
    voltage_deviation = abs(reading.voltage_v - baseline["voltage_baseline_v"]) > baseline["voltage_deviation_threshold_v"]

    if current_spike and imu_vibration:
        # Both signals correlated → high confidence, single event
        hits.append(_RuleHit(
            rule_name="INA226 current spike + IMU vibration (multi-sensor fusion)",
            attack_type=AttackType.ROGUE_COMPONENT,
            confidence=CONFIDENCE_HIGH,
            priority=4,
        ))
    elif current_spike and voltage_deviation:
        # Current spike + voltage deviation → high confidence
        hits.append(_RuleHit(
            rule_name="INA226 current spike + voltage deviation",
            attack_type=AttackType.ROGUE_COMPONENT,
            confidence=CONFIDENCE_HIGH,
            priority=4,
        ))
    elif current_spike:
        # Single signal: current spike only
        hits.append(_RuleHit(
            rule_name="INA226 current spike (single signal)",
            attack_type=AttackType.ROGUE_COMPONENT,
            confidence=CONFIDENCE_MEDIUM,
            priority=5,
        ))
    elif imu_vibration and voltage_deviation:
        # Vibration + voltage deviation without current spike
        hits.append(_RuleHit(
            rule_name="IMU vibration + voltage deviation",
            attack_type=AttackType.ROGUE_COMPONENT,
            confidence=CONFIDENCE_MEDIUM,
            priority=5,
        ))

    # ── Rule 5: Thermal / Rework Tampering (Priority 6) ───────────
    # Temperature deviation from baseline (e.g., soldering rework)
    if reading.temperature_c is not None:
        temp_deviation = abs(reading.temperature_c - baseline["temperature_baseline_c"])
        if temp_deviation > baseline["temperature_deviation_threshold_c"]:
            hits.append(_RuleHit(
                rule_name=f"Temperature deviation ({temp_deviation:.1f}°C from baseline)",
                attack_type=AttackType.THERMAL_TAMPERING,
                confidence=CONFIDENCE_MEDIUM,
                priority=6,
            ))

    # ── Rule 6: Unauthorized Movement (Priority 7) ────────────────
    # Sustained tilt/displacement without vibration burst
    imu_displacement = reading.imu_accel_g > baseline["imu_displacement_threshold_g"]
    imu_rotation = reading.imu_gyro_dps > baseline["imu_gyro_threshold_dps"]

    if (imu_displacement or imu_rotation) and not imu_vibration:
        signals = []
        if imu_displacement:
            signals.append(f"accel={reading.imu_accel_g:.2f}g")
        if imu_rotation:
            signals.append(f"gyro={reading.imu_gyro_dps:.1f}dps")
        hits.append(_RuleHit(
            rule_name=f"Sustained IMU displacement ({', '.join(signals)})",
            attack_type=AttackType.UNAUTHORIZED_MOVEMENT,
            confidence=CONFIDENCE_MEDIUM,
            priority=7,
        ))

    # ── Build result ───────────────────────────────────────────────
    raw_signals = {
        "current_ma": reading.current_ma,
        "imu_accel_g": reading.imu_accel_g,
        "imu_gyro_dps": reading.imu_gyro_dps,
        "voltage_v": reading.voltage_v,
        "reed_switch": reading.reed_switch,
        "hash_ok": reading.hash_ok,
        "rf_flag": reading.rf_flag,
        "temperature_c": reading.temperature_c,
    }

    if hits:
        # Sort by priority (lowest number = highest priority)
        hits.sort(key=lambda h: h.priority)
        top_hit = hits[0]

        result = ClassificationResult(
            device_id=reading.device_id,
            timestamp=reading.timestamp,
            tampered=True,
            attack_type=top_hit.attack_type,
            confidence=top_hit.confidence,
            compliance_status=ComplianceStatus.FAILED,
            raw_signals=raw_signals,
            triggered_rules=[h.rule_name for h in hits],
        )
        logger.warning(
            "TAMPER DETECTED on %s: %s (confidence=%d%%, rules=%s)",
            reading.device_id,
            top_hit.attack_type.value,
            top_hit.confidence,
            [h.rule_name for h in hits],
        )
    else:
        result = ClassificationResult(
            device_id=reading.device_id,
            timestamp=reading.timestamp,
            tampered=False,
            attack_type=AttackType.NORMAL,
            confidence=100,
            compliance_status=ComplianceStatus.PASSED,
            raw_signals=raw_signals,
            triggered_rules=[],
        )
        logger.debug("Normal operation on %s", reading.device_id)

    return result
