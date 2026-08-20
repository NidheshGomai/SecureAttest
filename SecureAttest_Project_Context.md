# SecureAttest — Full Project Context for Antigravity

## 1. What This Project Is

SecureAttest is a retrofit tamper-attestation module for weighing/measuring
instruments (fuel dispensers, electricity/water meters, POS systems, fare
meters). It attaches externally to a target device, detects physical and
digital tampering in real time, **classifies the exact type of attack**
(not just yes/no), and reports through a dual-visibility system: regulators
see compliance pass/fail + attack category, private device owners see full
forensic detail on their own side.

This is being built for a Smart India Hackathon–style internal round, with
a working physical prototype (two breadboards) and a live demo.

## 2. Problem Statement

Tampering in weighing/measuring instruments (broken seals, firmware hacks,
rogue inserted components, remote signal injection) currently goes
undetected and unproven. Consumers get cheated, regulators can't inspect
every device, and private companies have no way to prove device integrity
without exposing their own operational data to a central authority.

## 3. Physical Prototype (already designed — two separate breadboards)

### Breadboard 1 — Fuel Dispenser Simulator (the device being tampered with)
- Arduino Nano/ESP32 running a fake meter display (OLED, SSD1306, I2C)
- Start button → begins a normal, honest counting rate on the OLED
- **Hidden tamper switch** → attacker's secret switch. When flipped:
  - Software: OLED counting rate changes (visible fraud on the display)
  - Hardware: same switch signal drives an NPN transistor (2N2222) which
    powers a small 3V vibration motor (with 1N4007 flyback diode)
- The vibration motor is the single physical "tamper signature" — it both
  shakes the enclosure and draws a detectable current spike.

### Breadboard 2 — SecureAttest Module (the detector, attached externally)
- ESP32-S3 (main MCU) — reads all sensors, runs the classification logic
- ESP32-S3 #2 + external antenna — dedicated BLE/Wi-Fi scanner, runs in
  promiscuous scan mode to flag unauthorized wireless transmitters planted
  near/inside the device (this replaced an earlier GPS module — too
  expensive, dropped)
- IMU (MPU6050, I2C) — detects movement/vibration/tilt
- INA226 current sensor (I2C) — detects power-signature shifts (rogue
  component insertion, motor activation)
- Voltage sensor (resistor divider → ADC) — detects electrical/wiring
  tampering
- Temperature sensor (I2C, optional) — detects abnormal thermal activity
  (e.g. unauthorized soldering/rework)
- Secure element (ATECC608A, I2C) — stores keys, signs/encrypts logs so
  they can't be forged after the fact
- Reed switch + conductive tamper loop (GPIO) — detects enclosure breach
- Status LED/buzzer (GPIO) — local alert
- Local flash (SPI) — stores encrypted logs on-device
- Power tap from host device, electrically isolated from host's own
  data/logic lines (this isolation is the core privacy claim — SecureAttest
  only ever sees physical/electrical signals, never the host's actual data)

### Connections between the two boards
Only two links: (1) the tamper switch's current draw is jumpered over to
Breadboard 2's INA226, (2) Breadboard 2 physically rests against/near
Breadboard 1 so the IMU picks up the vibration. Everything else is
independent — this separation is intentional and is part of the pitch.

### Demo-stage data link
ESP32-S3 (main) → USB-Serial (UART, wired) → laptop running Python
(`pyserial`). Wired chosen deliberately over Wi-Fi for a judged demo — zero
network dependency, no drop risk. Production version would use Wi-Fi/4G.

## 4. Three-Tier Software Architecture

```
ESP32-S3 (edge)          Backend server (laptop)         Dashboard (browser)
- reads sensors          - receives sensor JSON           - fetches from
- basic threshold         via serial                        backend API
  checks only            - runs classification            - shows live
- firmware hash           engine (THIS IS THE               status, alerts,
  check on boot            AI/ML PART)                       attack type,
- packages JSON,         - stores logs (SQLite)             compliance
  sends over UART         - exposes REST API                pass/fail
```

The ESP32 is intentionally "dumb" — no ML runs on-device. All intelligence
lives in the backend server. This also reinforces the privacy pitch: the
"thinking" happens off the isolated co-processor.

## 5. AI/ML Component — Detailed Spec (this is the current focus)

### 5.1 What it needs to do
Take a stream of sensor readings and output:
1. **`tampered`**: boolean
2. **`attack_type`**: one of a fixed category set (below)
3. **`confidence`**: 0–100%
4. **`compliance_status`**: PASS / FAIL (derived from tampered)

### 5.2 Attack categories to classify
| Category | Primary signal(s) | Secondary/confirming signal(s) |
|---|---|---|
| Enclosure breach | Reed switch / tamper loop broken (GPIO) | — |
| Unauthorized movement | IMU: sustained tilt/displacement pattern | — |
| Rogue component / electrical tampering | INA226: current spike outside baseline | IMU: vibration burst (motor-driven tamper), voltage sensor deviation |
| Firmware tampering | Boot-time hash mismatch (reported once per boot, not continuous) | — |
| Unauthorized wireless signal | ESP32-S3 #2: BLE/Wi-Fi scan flag = true | — |
| Thermal/rework tampering (optional) | Temperature sensor: deviation from baseline | — |
| No tampering / normal operation | All readings within baseline bounds | — |

Note the dispenser demo scenario deliberately fires **two independent
signals at once** (INA226 current spike + IMU vibration) from a single
tamper-switch trigger — this is meant to be classified as one event
("Mechanical/Electrical Tampering") using both signals for higher
confidence, not two separate events. The classifier should treat
correlated multi-sensor spikes within a short time window as one incident.

### 5.3 MVP approach (recommended starting point)
A **rule-based / threshold classifier** in Python — no trained model
needed for the working prototype:

```python
# conceptual sketch, not final code
def classify(reading):
    if reading.reed_switch_broken:
        return "Enclosure Breach", high_confidence
    if reading.hash_mismatch:
        return "Firmware Tampering", high_confidence
    if reading.rf_flag:
        return "Unauthorized Wireless Signal", high_confidence
    if reading.current_spike and reading.imu_vibration:
        return "Rogue Component / Electrical Tampering", high_confidence
    elif reading.current_spike or reading.imu_vibration:
        return "Possible Tampering (single signal)", medium_confidence
    if reading.imu_displacement and not reading.imu_vibration:
        return "Unauthorized Movement", high_confidence
    return "Normal Operation", n/a
```

Baselines/thresholds should be calibrated per-device (e.g. "normal" current
draw for this specific fuel dispenser simulator) — store as a config, not
hardcoded, so the same logic generalizes to other device types later.

### 5.4 Path to a real trained model (post-MVP / stretch goal)
- **Data**: since real tamper data doesn't exist, generate synthetic
  training data by running controlled tamper scenarios repeatedly on the
  physical prototype (open seal N times, trigger motor N times, flash
  modified firmware N times, move device N times) and logging raw sensor
  traces for each labeled event, plus long stretches of normal operation
  as negative examples.
- **Features**: rolling statistics per signal (mean, std dev, rate of
  change, peak, duration) over a sliding time window, rather than raw
  instantaneous values — tampering shows up as a pattern over time, not a
  single reading.
- **Model**: start simple — a small `scikit-learn` classifier (Random
  Forest or Gradient Boosted Trees work well on small tabular sensor data
  and are easy to explain to non-ML judges/evaluators). A neural net is
  overkill at this data scale and harder to justify live.
- **Multi-sensor fusion**: this is the literature-survey-grounded
  differentiator (see reference papers on multimodal sensor fusion for
  tamper/theft detection) — the model should take correlated readings
  across sensors as joint input, not classify each sensor independently.
- **Output layer**: same three fields as the rule-based version
  (`attack_type`, `confidence`, `tampered`), so the backend API and
  dashboard don't need to change when swapping rule-based → trained model.
- **Evaluation**: false positive rate and false negative rate per attack
  category, reported per class, not just overall accuracy — this is
  explicitly called out in the original PS evaluation criteria.

### 5.5 Privacy-preserving reporting layer (also AI/ML-adjacent)
Two output views from the same classification result:
- **Regulator view**: `compliance_status` + `attack_type` + `device_id` +
  `timestamp` only.
- **Private/internal view**: full sensor trace, confidence breakdown,
  raw log, root-cause detail.
For the MVP this can just be two different API response shapes/dashboard
views off the same backend record — no need for real cryptographic
zero-knowledge proofs at prototype stage (that was explicitly cut from
the MVP scope earlier, mentioned only as future work).

## 6. Backend/API Shape (for the dashboard to consume)

```json
{
  "device_id": "fuel_dispenser_001",
  "timestamp": "2026-08-20T14:32:17Z",
  "tampered": true,
  "attack_type": "Rogue Component / Electrical Tampering",
  "confidence": 94,
  "compliance_status": "FAILED",
  "raw_signals": {
    "current_ma": 245,
    "imu_delta_g": 0.8,
    "reed_switch": false,
    "hash_ok": true,
    "rf_flag": false
  }
}
```

## 7. What's Already Built / Decided (don't redo)
- Problem statement, PS title, USP lines (technical + non-technical)
- Full component list + wiring/connection logic for both breadboards
- Two-tier dashboard concept (regulator vs private view)
- Literature survey (6 papers, 2023–2026, already cited in the PPT)
- PPT deck (draft 2, template-compliant, flowchart-only format)
- Full video voiceover script, slide-by-slide with timings

## 8. What's Being Worked On Now
The AI/ML classification engine described in Section 5 — starting with the
rule-based MVP (Section 5.3), with the backend server (Python/FastAPI or
Flask) reading from serial, classifying, logging to SQLite, and exposing
the API shape in Section 6 for the dashboard to consume.

## 9. Constraints to Respect
- No real ML training data exists yet — synthetic/simulated data only.
- ESP32 does sensing + transmission only, never classification.
- Keep the rule-based and trained-model versions API-compatible so one can
  swap in for the other without touching the dashboard.
- Wired USB-serial for the demo, not Wi-Fi.
- Budget/parts are already fixed (Section 3) — don't propose new hardware.
