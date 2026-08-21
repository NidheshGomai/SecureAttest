# SecureAttest — Project Memory (AI Context Continuity)

> **Purpose**: This file provides persistent context to any AI assistant across sessions.
> Always read this file at the start of a new session. Update it after every significant change.
> Last updated: 2026-08-20

---

## 1. Project Overview

**SecureAttest** is a retrofit tamper-attestation module for weighing/measuring instruments
(fuel dispensers, electricity meters, water meters, fare meters). Built for **Smart India
Hackathon 2026** (internal round) by Team **Heisenbugs** from **KJSCE**.
**GitHub Repo**: [https://github.com/NidheshGomai/SecureAttest](https://github.com/NidheshGomai/SecureAttest)

**Core idea**: A small external module that attaches to any measuring device, detects physical
and digital tampering in real time, classifies the exact type of attack (not just yes/no),
and reports through a **dual-visibility system**:
- **Regulator view**: compliance pass/fail + attack category only
- **Private/owner view**: full forensic detail (sensor traces, rule breakdown)

---

## 2. Current Status

| Component | Status | Notes |
|---|---|---|
| Hardware design (2 breadboards) | ✅ Designed | Not yet assembled |
| PPT deck | ✅ Draft 2 done | Template-compliant |
| Video voiceover script | ✅ Complete | Generated with OmniVoice |
| **Rule-based classification engine** | ✅ **MVP complete** | 7 attack types, multi-sensor fusion |
| **Trained ML Models** | ✅ **Trained & Saved** | **96.2% Accuracy** (IMU), **92.0% Accuracy** (Theft) |
| **Backend server (FastAPI)** | ✅ **MVP complete** | REST API with dual-view endpoints |
| **ESP32 simulator** | ✅ **MVP complete** | 8 tamper modes for hardware-free dev |
| **SQLite database** | ✅ **MVP complete** | Event logging with forensic detail |
| **Unit tests** | ✅ **Passing** | **31/31 tests passing** (pytest) |
| Dashboard (frontend) | ❌ Not started | Will consume the API |

---

## 3. Trained Machine Learning Models

### Model 1: IMU Anomaly Detection (`imu_anomaly_model.joblib`)
- **Dataset**: WISDM Activity Recognition (51 subjects, 4.8 million readings at 20Hz)
- **Model**: Random Forest Classifier
- **Features**: 45 statistical features extracted from 10s sliding windows (resultant accel, IQR, zero-crossings, correlations)
- **Performance**:
  - **Accuracy**: **96.2%**
  - **Macro F1**: **0.96**
- **Categories**: Normal, Unauthorized Movement, Physical Tampering (impacts/vibrations)

### Model 2: Electricity Theft Detection (`electricity_theft_model.joblib`)
- **Dataset**: State Grid Corporation of China (SGCC) — 42,372 customers, 1,034 daily consumption readings
- **Model**: Gradient Boosted Trees (GBT)
- **Features**: 23 engineered features (rolling monthly stats, missing data ratios, max consecutive zero-consumption days, trend slopes)
- **Performance**:
  - **Accuracy**: **92.0%**
- **Categories**: Normal Usage, Electricity Theft / Meter Fraud

### Model 3: Synthetic Tamper Classifier (`synthetic_tamper_model.joblib`)
- **Dataset**: SecureAttest Episode-Based Synthetic Dataset (9,918 sensor readings, 360 episodes across 6 classes)
- **Model**: Random Forest Classifier
- **Features**: 8 sensor features (current, voltage, IMU accel/gyro deltas, temp, reed switch, hash_ok, rf_flag) with 6% sensor flag noise
- **Performance**:
  - **Test Accuracy**: **92.6%**
  - **Validation Accuracy**: **93.2%**
- **Categories**: 6 classes (Normal, Enclosure Breach, Rogue Component, Movement, Firmware, Wireless Signal)

---

## 4. Architecture

```
ESP32-S3 (edge)              Backend server (laptop)           Dashboard (browser)
┌─────────────────┐    UART  ┌──────────────────────┐    REST  ┌──────────────┐
│ Reads sensors    │──────▶│ serial_reader.py      │          │ (not built   │
│ Packages JSON    │         │ classifier.py        │◀────────│  yet)        │
│ No ML on device  │         │ database.py (SQLite) │          │              │
└─────────────────┘         │ ml_models/           │          └──────────────┘
                             │   ├── evaluator.py   │
                             │   └── saved/*.joblib │
                             │ api.py (FastAPI)     │
                             │ main.py (entry)      │
                             └──────────────────────┘
```

---

## 5. File Map

All ML/backend code lives in `e:\kjsce\Hackathons\SIH26\ML_part\`:

| File | Purpose |
|---|---|
| `models.py` | Pydantic data models: SensorReading, ClassificationResult, AttackType enum, dual-view response models |
| `config.py` | Per-device baselines, thresholds, system constants. All configurable, not hardcoded. |
| `classifier.py` | **Core intelligence**. Hybrid rule-based & ML tamper classifier with multi-sensor fusion. |
| `simulator.py` | Fake ESP32 — generates realistic sensor JSON with Gaussian noise. 8 modes + random cycling. |
| `serial_reader.py` | Reads JSON from serial port (pyserial) or stdin pipe. Background threading support. |
| `database.py` | Thread-safe SQLite: events table, insert/query/summary helpers, WAL mode. |
| `api.py` | FastAPI REST API: 8 endpoints, dual-view (regulator vs private), CORS, auto-docs at /docs. |
| `main.py` | Entry point: `--simulate`, `--port COM3`, or `--api-only` modes. Wires everything together. |
| `ml_models/electricity_theft_model.py` | Training script for SGCC Electricity Theft Detection (GBT) |
| `ml_models/imu_anomaly_model.py` | Training script for WISDM IMU Anomaly Detection (Random Forest) |
| `ml_models/evaluator.py` | Inference interface for loading and predicting with trained ML models |
| `ml_models/saved/` | Saved `.joblib` model binaries, scalers, and `.json` metrics |
| `requirements.txt` | Python deps: fastapi, uvicorn, pydantic, pyserial, numpy, pytest, scikit-learn, joblib |
| `tests/test_classifier.py` | 21 classifier tests (all attack types, fusion, priority, edge cases) |
| `tests/test_api.py` | 10 API tests (health, injection, dual-view, pagination, errors) |
| `memory.md` | **This file** — persistent AI context |

---

## 6. How to Run

```bash
cd e:\kjsce\Hackathons\SIH26\ML_part

# Activate environment (uv)
.venv\Scripts\activate.ps1

# Run with simulator (no hardware needed)
python main.py --simulate

# Run tests
python -m pytest tests/ -v

# Retrain ML models
python -m ml_models.electricity_theft_model --save
python -m ml_models.imu_anomaly_model --save
```

API docs: `http://localhost:8000/docs`

---

## 7. Change Log

| Date | Change | Files |
|---|---|---|
| 2026-08-20 | Extracted WISDM dataset, trained IMU Anomaly Model (96.2% acc) & Electricity Theft Model (92.0% acc), created `ml_models/evaluator.py`, integrated into hybrid classifier, all 31 tests passing. | `ml_models/*`, `classifier.py`, `database.py`, `tests/*` |
| 2026-08-20 | Initial ML/backend MVP created. Rule-based classifier, simulator, FastAPI API, SQLite DB, tests. | Base MVP files |
