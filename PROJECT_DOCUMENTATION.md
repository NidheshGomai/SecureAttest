# SecureAttest — Complete Technical Documentation & Team Guide

> **Project**: SecureAttest — Retrofit Tamper-Attestation Module for Measuring Instruments  
> **Event**: Smart India Hackathon 2026 (Internal Round)  
> **Team**: Heisenbugs (KJSCE)  
> **GitHub Repository**: [https://github.com/NidheshGomai/SecureAttest](https://github.com/NidheshGomai/SecureAttest)  
> **Last Updated**: August 22, 2026

---

## 1. Executive Summary

**SecureAttest** is an external, retrofit security module designed to catch physical and digital tampering in weighing and measuring instruments (fuel dispensers, electricity meters, water meters, fare meters) in real time.

Instead of just outputting a simple "tampered yes/no", SecureAttest **classifies the exact category of attack** (e.g., enclosure breach, rogue microchip insertion, firmware alteration, unauthorized wireless signals, or movement).

It features a **Dual-View Privacy System**:
- **Regulator View**: Returns only compliance `PASS` or `FAIL` + the attack category (protects device owner's operational privacy).
- **Private/Owner View**: Returns raw sensor traces, confidence scores, and rule explainability for internal diagnostics.

---

## 2. Hardware Architecture & System Circuit

The physical system consists of **two isolated breadboards** linked via non-electrical coupling to ensure complete privacy and hardware isolation from the target machine:

```
┌──────────────────────────────────────────────────┐         Non-Electrical Coupling         ┌──────────────────────────────────────────────────┐
│     1. FUEL DISPENSER SIMULATOR (Breadboard 1)   │                                         │       2. SECUREATTEST MODULE (Breadboard 2)      │
│                                                  │                                         │                                                  │
│   ┌──────────────┐          ┌────────────────┐   │   ── Vibration (Physical Contact) ──▶   │   ┌──────────────┐          ┌────────────────┐   │
│   │ Arduino Nano │─────────▶│  SSD1306 OLED  │   │                                         │   │  ESP32-S3    │─────────▶│ MPU-9250 IMU   │   │
│   └──────┬───────┘          └────────────────┘   │                                         │   │    MAIN      │          └────────────────┘   │
│          │                                       │   ── Current Spike (Shared Power Tap) ─▶│   │ (Co-Processor│─────────▶│ INA226 Current │   │
│          ▼                                       │                                         │   └──────┬───────┘          └────────────────┘   │
│   ┌──────────────┐          ┌────────────────┐   │                                         │          │                  ┌────────────────┐   │
│   │Tamper Switch │─────────▶│ 2N2222 Motor   │   │                                         │          ├─────────────────▶│ Voltage Sensor │   │
│   └──────────────┘          └────────────────┘   │                                         │          │                  └────────────────┘   │
└──────────────────────────────────────────────────┘                                         │          ├─────────────────▶│ Reed Switch    │   │
                                                                                             │          │                  └────────────────┘   │
                                                                                             │          ├─────────────────▶│ ATECC608A      │   │
                                                                                             │          │                  └────────────────┘   │
                                                                                             │          ├─────────────────▶│ ESP32-S3 #2 RF │   │
                                                                                             │          │                  └────────────────┘   │
                                                                                             │          ▼                                       │
                                                                                             │    USB-Serial (UART JSON Stream)                 │
                                                                                             └──────────────────┬───────────────────────────────┘
                                                                                                                │
                                                                                                                ▼
                                                                                             ┌──────────────────────────────────────────────────┐
                                                                                             │            3. BACKEND & DASHBOARD                │
                                                                                             │   (Python Classifier + SQLite + FastAPI Server)  │
                                                                                             └──────────────────────────────────────────────────┘
```

### Key Hardware Circuit Interactions:
1. **Target Machine (Breadboard 1)**: An Arduino Nano runs an OLED counter. Flipping the **Hidden Tamper Switch** speeds up the OLED counter (software fraud) AND activates a vibration motor via a 2N2222 transistor.
2. **Detector Module (Breadboard 2)**: An ESP32-S3 reads sensors without touching the Arduino's data lines. The **MPU IMU** picks up the motor vibration, while the **INA226** detects the current spike on the power rail.
3. **Wired Data Link**: The ESP32-S3 formats readings into JSON lines and streams them via USB-UART (115200 baud) to the laptop backend.

---

## 3. Attack Categories & Detection Matrix

SecureAttest classifies 6 specific attack types (plus normal operation):

| # | Attack Category | Real-World Scenario | Primary Sensor(s) | Detection Logic |
|---|---|---|---|---|
| 1 | **Enclosure Breach** | Prying open the protective case or breaking security seals. | Reed Switch / Tamper Loop | GPIO line opens / seal loop broken (`reed_switch = False`) |
| 2 | **Firmware Tampering** | Re-flashing target MCU with hacked firmware. | Cryptographic Boot Check | Hash mismatch on startup (`hash_ok = False`) |
| 3 | **Unauthorized Wireless Signal** | Planting a hidden remote receiver or rogue BLE/Wi-Fi chip inside. | ESP32-S3 #2 RF/BLE Scanner | RF scanner flags rogue signal (`rf_flag = True`) |
| 4 | **Rogue Component / Electrical** | Soldering micro-chips, relays, or micro-motors (e.g. fuel pump remote chip). | **Multi-Sensor Fusion**: INA226 Current + MPU IMU | Correlated hit: Current spike (>140mA) + IMU vibration (>0.5g) together |
| 5 | **Thermal / Rework** | Using a soldering iron or heat gun to modify circuit boards. | Temperature Sensor | Thermal deviation >10°C from baseline |
| 6 | **Unauthorized Movement** | Tipping, relocating, or stealing the meter from its mount. | MPU IMU (Accel & Gyro) | Sustained tilt (>0.3g) or rotation (>50 dps) without vibration |
| — | **Normal Operation** | Honest machine operation without interference. | All Sensors | All readings remain within calibrated device baselines |

---

## 4. Machine Learning & AI Pipeline

The software uses a **Hybrid Classifier System** combining real-time rule-based threshold evaluation with **3 trained machine learning models**:

```
                              ┌─────────────────────────────────────────┐
                              │           Incoming Reading              │
                              └─────────────────────────────────────────┘
                                                   │
                                                   ▼
                              ┌─────────────────────────────────────────┐
                              │     Priority Rule Engine (classifier.py)│
                              │  (Enclosure > Hash > RF > Electrical)   │
                              └─────────────────────────────────────────┘
                                                   │
                                                   ▼
                              ┌─────────────────────────────────────────┐
                              │      MLEvaluator (ml_models/evaluator)  │
                              └─────────────────────────────────────────┘
                                /                  │                  \
                               /                   │                   \
                              ▼                    ▼                    ▼
                    ┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐
                    │  IMU Anomaly ML  │ │ Electricity Theft│ │ Synthetic Tamper │
                    │   (WISDM RF)     │ │   (SGCC GBT)     │ │   (Episode RF)   │
                    │   Acc: 96.2%     │ │   Acc: 92.0%     │ │   Acc: 92.6%     │
                    └──────────────────┘ └──────────────────┘ └──────────────────┘
```

### Summary of Trained Models:

1. **IMU Anomaly Detection Model** ([`ml_models/imu_anomaly_model.py`](file:///e:/kjsce/Hackathons/SIH26/ML_part/ml_models/imu_anomaly_model.py)):
   - **Dataset**: WISDM Activity Recognition (51 subjects, 4.8M readings at 20Hz).
   - **Model**: Random Forest Classifier.
   - **Features**: 45 statistical features extracted over 10s sliding windows (resultant acceleration, per-axis std/range/IQR, zero-crossings, correlations).
   - **Performance**: **96.2% Accuracy** (F1 Macro: 0.96).

2. **Electricity Theft Model** ([`ml_models/electricity_theft_model.py`](file:///e:/kjsce/Hackathons/SIH26/ML_part/ml_models/electricity_theft_model.py)):
   - **Dataset**: State Grid Corporation of China (SGCC) (42,372 customers, 1,034 daily readings).
   - **Model**: Gradient Boosted Trees (GBT).
   - **Features**: 23 engineered features (rolling monthly stats, missing data ratios, zero-consumption runs, trend slopes).
   - **Performance**: **92.0% Accuracy**.

3. **Synthetic Tamper Model** ([`synthetic dataset/generate_synthetic_dataset.py`](file:///e:/kjsce/Hackathons/SIH26/ML_part/synthetic%20dataset/generate_synthetic_dataset.py)):
   - **Dataset**: Episode-based synthetic sensor dataset (9,918 rows across 360 contiguous episodes with 6% sensor flag noise).
   - **Model**: Random Forest Classifier.
   - **Performance**: **92.6% Test Accuracy** (93.2% Validation Accuracy).

---

## 5. File-by-File Module Guide

All ML/backend code resides under [`ML_part/`](file:///e:/kjsce/Hackathons/SIH26/ML_part/):

```
ML_part/
├── models.py                       # Pydantic data contracts (SensorReading, ClassificationResult, Response Views)
├── config.py                       # Per-device baseline profiles & system thresholds
├── classifier.py                   # Priority-ordered rule engine with multi-sensor fusion
├── simulator.py                    # ESP32 hardware simulator (8 tamper modes)
├── serial_reader.py                # Serial UART / stdin JSON line reader
├── database.py                     # Thread-safe SQLite storage (WAL mode)
├── api.py                          # FastAPI server with Dual-View endpoints
├── main.py                         # System entry point orchestrator (--simulate / --port)
├── memory.md                       # AI context persistence file
├── requirements.txt                # Python dependencies
├── ml_models/                      # Trained ML models package
│   ├── evaluator.py                # ML Model Evaluator & Predictor interface
│   ├── imu_anomaly_model.py        # WISDM IMU training script
│   ├── electricity_theft_model.py  # SGCC Theft training script
│   └── saved/                      # Trained model binaries (.joblib & metrics JSON)
├── synthetic dataset/              # Synthetic dataset generation & training pipeline
│   ├── generate_synthetic_dataset.py # Episode-based synthetic dataset generator
│   └── train_classifier.py         # Synthetic classifier trainer
└── tests/                          # Automated test suite (31 tests)
    ├── test_classifier.py          # Classifier unit tests
    └── test_api.py                 # REST API integration tests
```

### What Each Core File Does:

- [`models.py`](file:///e:/kjsce/Hackathons/SIH26/ML_part/models.py): Defines strict Pydantic schemas. `SensorReading` validates incoming ESP32 JSON. `ClassificationResult` structures the classifier output. `RegulatorView` and `ForensicView` define the API contracts.
- [`config.py`](file:///e:/kjsce/Hackathons/SIH26/ML_part/config.py): Contains threshold baselines for different machine types (`fuel_dispenser_001`, `electricity_meter_001`, `fare_meter_001`).
- [`classifier.py`](file:///e:/kjsce/Hackathons/SIH26/ML_part/classifier.py): The main classification logic. Evaluates rules in priority order and combines INA226 current + MPU IMU into single attack events.
- [`simulator.py`](file:///e:/kjsce/Hackathons/SIH26/ML_part/simulator.py): Generates simulated ESP32 sensor streams with realistic Gaussian noise. Supports 8 tamper modes (`normal`, `vibration_tamper`, `enclosure_breach`, `movement`, `firmware`, `wireless`, `thermal`, `random`).
- [`serial_reader.py`](file:///e:/kjsce/Hackathons/SIH26/ML_part/serial_reader.py): Ingests serial JSON lines from either COM port (`pyserial`) or stdin pipe, classifies them, and logs them via `database.py`.
- [`database.py`](file:///e:/kjsce/Hackathons/SIH26/ML_part/database.py): Handles SQLite storage (`events.db`). Thread-safe with WAL mode, supports pagination, device status lookup, and tamper summary statistics.
- [`api.py`](file:///e:/kjsce/Hackathons/SIH26/ML_part/api.py): FastAPI web server. Exposes CORS-enabled REST endpoints for the dashboard.
- [`main.py`](file:///e:/kjsce/Hackathons/SIH26/ML_part/main.py): Entry point CLI. Wires simulator/serial reader, database, and FastAPI server together.

---

## 6. REST API Endpoints

The API server runs at `http://localhost:8000`. Interactive docs are available at `http://localhost:8000/docs`.

| Method | Path | Target View | Description |
|---|---|---|---|
| `GET` | `/api/v1/health` | System | Health check & service status |
| `GET` | `/api/v1/status/{device_id}` | Both | Latest status for a specific device |
| `GET` | `/api/v1/events` | Both | Paginated event history (supports `device_id` & `tampered_only` filters) |
| `GET` | `/api/v1/events/{id}` | Private | Full detail for a single event by ID |
| `GET` | `/api/v1/compliance/{device_id}` | **Regulator** | **Compliance View**: Returns `PASS`/`FAIL` + attack category only (no raw data) |
| `GET` | `/api/v1/forensics/{device_id}` | **Private** | **Forensic View**: Returns raw sensor traces, confidence scores, and rule breakdown |
| `GET` | `/api/v1/summary/{device_id}` | Both | Tamper event counts and attack type percentage breakdown |
| `POST`| `/api/v1/readings` | Dev/Test | Manually inject a sensor reading for testing |

---

## 7. How to Setup, Run & Test

### Environment Setup (`uv` or `pip`)
```bash
cd e:\kjsce\Hackathons\SIH26\ML_part

# Activate virtual environment (uv)
.venv\Scripts\activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### Running the Backend with Hardware Simulator
```bash
python main.py --simulate
```
*Output*: Launches the simulator in `random` mode, processes sensor readings through the classifier, logs them to SQLite, and hosts the API at `http://localhost:8000`.

### Running with Real ESP32 Hardware
```bash
python main.py --port COM3 --baud 115200
```

### Running Automated Test Suite
```bash
python -m pytest tests/ -v
```
*Result*: Runs 31 unit and API integration tests (`31 passed in ~2.0s`).

---

## 8. What Remains To Be Done

1. **Web Dashboard Frontend**: Build a live Next.js / Vite web UI with two tabs (Regulator View vs Private Forensic View) to display live graphs and alerts during presentation demos.
2. **ESP32 Firmware**: Flash the C++ Arduino code onto the ESP32-S3 MCU on Breadboard 2 to read INA226, MPU IMU, Reed switch, and Voltage divider.
3. **Physical Hardware Demonstration Assembly**: Wire up the two breadboards and verify the end-to-end flow (flipping physical switch ➔ backend detects Rogue Component ➔ Dashboard turns RED).
