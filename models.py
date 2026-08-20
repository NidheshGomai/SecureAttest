"""
SecureAttest — Pydantic Data Models

Defines the strict JSON contracts used across all components:
- SensorReading: what the ESP32 (or simulator) sends
- ClassificationResult: what the classifier outputs
- AttackType: fixed enum of tamper categories
"""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class AttackType(str, Enum):
    """Fixed set of tamper attack categories.

    Priority order (highest → lowest) matches classifier rule ordering:
    1. Enclosure Breach
    2. Firmware Tampering
    3. Unauthorized Wireless Signal
    4. Rogue Component / Electrical Tampering (multi-sensor fusion)
    5. Thermal / Rework Tampering
    6. Unauthorized Movement
    7. Normal Operation
    """
    ENCLOSURE_BREACH = "Enclosure Breach"
    FIRMWARE_TAMPERING = "Firmware Tampering"
    UNAUTHORIZED_WIRELESS = "Unauthorized Wireless Signal"
    ROGUE_COMPONENT = "Rogue Component / Electrical Tampering"
    THERMAL_TAMPERING = "Thermal / Rework Tampering"
    UNAUTHORIZED_MOVEMENT = "Unauthorized Movement"
    NORMAL = "Normal Operation"


class ComplianceStatus(str, Enum):
    """Compliance result derived from tampered flag."""
    PASSED = "PASSED"
    FAILED = "FAILED"


class SensorReading(BaseModel):
    """Raw sensor data from the ESP32 module.

    This matches the JSON format sent over UART (serial) from the ESP32-S3.
    All fields are required except temperature_c (optional sensor).
    """
    device_id: str = Field(..., description="Unique device identifier, e.g. 'fuel_dispenser_001'")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="ISO 8601 timestamp")

    # INA226 current sensor
    current_ma: float = Field(..., description="Current draw in milliamps from INA226")

    # MPU6050 IMU
    imu_accel_g: float = Field(..., description="Acceleration magnitude in g from MPU6050")
    imu_gyro_dps: float = Field(..., description="Gyroscope magnitude in degrees/sec from MPU6050")

    # Voltage sensor (resistor divider → ADC)
    voltage_v: float = Field(..., description="Voltage reading from ADC divider")

    # Reed switch / tamper loop (GPIO)
    reed_switch: bool = Field(..., description="True = closed/intact, False = opened/breached")

    # Firmware hash check (reported once per boot)
    hash_ok: bool = Field(..., description="True = firmware hash matches, False = tampered")

    # BLE/Wi-Fi scanner flag (ESP32-S3 #2)
    rf_flag: bool = Field(..., description="True = unauthorized wireless signal detected")

    # Temperature sensor (optional)
    temperature_c: Optional[float] = Field(None, description="Temperature in Celsius (optional sensor)")


class ClassificationResult(BaseModel):
    """Output of the tamper classification engine.

    This is the core data structure consumed by the API layer and stored in SQLite.
    Contains both the verdict and full forensic detail for explainability.
    """
    device_id: str
    timestamp: datetime
    tampered: bool = Field(..., description="Master tamper flag")
    attack_type: AttackType = Field(..., description="Classified attack category")
    confidence: int = Field(..., ge=0, le=100, description="Confidence score 0-100")
    compliance_status: ComplianceStatus = Field(..., description="PASSED or FAILED")
    raw_signals: dict = Field(..., description="Full sensor snapshot for forensic view")
    triggered_rules: list[str] = Field(
        default_factory=list,
        description="List of rule names that fired (for explainability)"
    )


class RegulatorView(BaseModel):
    """Regulator-facing API response — compliance info only, no raw data."""
    device_id: str
    timestamp: datetime
    tampered: bool
    attack_type: str
    compliance_status: str


class ForensicView(BaseModel):
    """Private/owner-facing API response — full forensic detail."""
    device_id: str
    timestamp: datetime
    tampered: bool
    attack_type: str
    confidence: int
    compliance_status: str
    raw_signals: dict
    triggered_rules: list[str]
