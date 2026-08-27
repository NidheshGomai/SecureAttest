# SecureAttest — Project Memory (AI Context Continuity)

> **Purpose**: This file provides persistent context to any AI assistant across sessions.
> Always read this file at the start of a new session. Update it after every significant change.
> Last updated: 2026-08-27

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
| Hardware design (2 breadboards) | ✅ Designed | Breadboard 1 (Dispenser simulator) + Breadboard 2 (SecureAttest ESP32-S3) |
| PPT deck | ✅ Draft 2 done | Template-compliant |
| Video voiceover script | ✅ Complete | Generated with OmniVoice |
| **Rule-based classification engine** | ✅ **MVP complete** | 7 attack types, multi-sensor fusion |
| **Trained ML Models** | ✅ **Trained & Saved** | **96.2%** (IMU), **92.0%** (Theft), **92.6%** (Synthetic) |
| **Edge AI Classifier** | ✅ **Complete & Exported** | **93.9% Accuracy**, **4.14 µs** mean latency on C++ / ESP32-S3 |
| **Backend server (FastAPI)** | ✅ **MVP complete** | REST API with dual-view & Edge AI endpoints |
| **ESP32 simulator** | ✅ **MVP complete** | 8 tamper modes for hardware-free dev |
| **SQLite database** | ✅ **MVP complete** | Event logging with forensic detail |
| **Unit tests** | ✅ **Passing** | **37/37 tests passing** (pytest) |
| Dashboard (frontend) | ❌ Not started | Will consume the API |

---

## 3. Machine Learning & Edge AI Architecture

### Model 1: IMU Anomaly Detection (`imu_anomaly_model.joblib`)
- **Dataset**: WISDM Activity Recognition (51 subjects, 4.8 million readings at 20Hz)
- **Model**: Random Forest Classifier
- **Features**: 45 statistical features extracted from 10s sliding windows
- **Performance**: **96.2% Accuracy**, **0.96 Macro F1**

### Model 2: Electricity Theft Detection (`electricity_theft_model.joblib`)
- **Dataset**: State Grid Corporation of China (SGCC) — 42,372 customers
- **Model**: Gradient Boosted Trees (GBT)
- **Features**: 23 engineered features (rolling monthly stats, zero-consumption runs, trend slopes)
- **Performance**: **92.0% Accuracy**

### Model 3: Synthetic Tamper Classifier (`synthetic_tamper_model.joblib`)
- **Dataset**: SecureAttest Episode-Based Synthetic Dataset (9,918 sensor readings, 360 episodes across 6 classes)
- **Model**: Random Forest Classifier (200 trees)
- **Features**: 8 sensor features (current, voltage, IMU accel/gyro deltas, temp, reed switch, hash_ok, rf_flag) with 6% noise
- **Performance**: **92.6% Test Accuracy**

### Model 4: Edge AI On-Device Decision Tree (`firmware/edge_model.h` & `edge_classifier.py`)
- **Exported from**: Best single decision tree (#27 out of 200) extracted from `synthetic_tamper_model.joblib`
- **Target Runtime**: ESP32-S3 Microcontroller (C/C++ header, pure `if/else` logic, zero external libraries)
- **Performance**:
  - **Tree Accuracy**: **93.9%** (Depth: 10, Nodes: 283)
  - **Mean Inference Latency**: **4.14 µs** (sub-millisecond, 250x faster than 1ms)
  - **Code Size**: ~39.7 KB
- **Capabilities**: Full autonomous offline emergency alert (buzzers/LEDs) even if network/serial cable is cut.

---

## 4. System Architecture

```
ESP32-S3 (edge hardware)        Backend server (laptop)            Dashboard (browser)
┌─────────────────────────┐     ┌──────────────────────────┐ REST ┌──────────────┐
│ Reads sensors           │     │ serial_reader.py         │      │ (Not built   │
│ ⚡ Edge AI Classifier    │────▶│ classifier.py (Rules)    │◀─────│  yet)        │
│   (sub-ms local alert)  │UART │ database.py (SQLite)     │      └──────────────┘
│ Packages JSON           │     │ ml_models/               │
└─────────────────────────┘     │   ├── evaluator.py       │
                                │   ├── edge_classifier.py │
                                │   └── saved/*.joblib     │
                                │ api.py (FastAPI)         │
                                │ main.py (--edge-demo)    │
                                └──────────────────────────┘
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
| `api.py` | FastAPI REST API: dual-view (regulator vs private), Edge AI endpoints (`/api/v1/edge/`), CORS. |
| `main.py` | Entry point: `--simulate`, `--port COM3`, `--api-only`, or `--edge-demo` modes. |
| `ml_models/export_edge_model.py` | Exporter script converting trained Random Forest best tree → C++ `edge_model.h` & `edge_tree.json`. |
| `ml_models/edge_classifier.py` | Python edge emulator for laptop-side demo with nanosecond timing. |
| `ml_models/evaluator.py` | Inference interface loading IMU, Theft, Synthetic, and Edge models. |
| `ml_models/saved/` | Saved `.joblib` model binaries, scalers, metrics, and `edge_tree.json`. |
| `firmware/edge_model.h` | Standalone C/C++ header file containing the 93.9% accurate exported decision tree for ESP32-S3. |
| `firmware/edge_demo.ino` | Arduino IDE sketch demonstrating on-device Edge AI classification with mock scenarios. |
| `requirements.txt` | Python deps: fastapi, uvicorn, pydantic, pyserial, numpy, pytest, scikit-learn, joblib |
| `tests/test_classifier.py` | 25 classifier tests (attack types, fusion, priority, edge cases, Edge AI latency & accuracy). |
| `tests/test_api.py` | 12 API tests (health, injection, dual-view, pagination, Edge API endpoints, errors). |
| `memory.md` | **This file** — persistent AI context. |

---

## 6. How to Run

```bash
cd e:\kjsce\Hackathons\SIH26\ML_part

# Activate environment
.venv\Scripts\activate.ps1

# Run Edge AI demo mode (sub-millisecond latency proof)
python main.py --edge-demo

# Run backend with simulator
python main.py --simulate

# Run full test suite (37/37 passing)
python -m pytest tests/ -v

# Export Edge AI C++ header
python ml_models/export_edge_model.py
```

API docs: `http://localhost:8000/docs`

---

## 7. Change Log

| Date | Change | Files |
|---|---|---|
| 2026-08-27 | Implemented Edge AI engine: exported best decision tree (#27, 93.9% acc) to pure C++ `firmware/edge_model.h`, created Python `edge_classifier.py` (4.14 µs mean latency), added Arduino sketch `edge_demo.ino`, added `/api/v1/edge/` endpoints and `--edge-demo` flag, added 6 tests (37/37 passing), pushed to GitHub (`76e250c`). | `ml_models/export_edge_model.py`, `ml_models/edge_classifier.py`, `firmware/*`, `api.py`, `main.py`, `ml_models/evaluator.py`, `tests/*` |
| 2026-08-20 | Extracted WISDM dataset, trained IMU Anomaly Model (96.2% acc) & Electricity Theft Model (92.0% acc), created `ml_models/evaluator.py`, integrated into hybrid classifier, all 31 tests passing. | `ml_models/*`, `classifier.py`, `database.py`, `tests/*` |
| 2026-08-20 | Initial ML/backend MVP created. Rule-based classifier, simulator, FastAPI API, SQLite DB, tests. | Base MVP files |
