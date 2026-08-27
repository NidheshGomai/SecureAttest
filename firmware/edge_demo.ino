/*
 * ============================================================
 *  SecureAttest — Edge AI Demo Sketch for ESP32-S3
 * ============================================================
 *
 *  This Arduino IDE sketch demonstrates on-device Edge AI
 *  tamper classification running directly on the ESP32-S3
 *  microcontroller.
 *
 *  It reads sensor values, runs the edge_classify() function
 *  from edge_model.h, and:
 *    - Prints classification results to Serial (for monitoring)
 *    - Activates BUZZER + LED if tamper is detected
 *    - Reports inference time in microseconds
 *
 *  Hardware Connections (ESP32-S3):
 *    - INA226 (I2C): SDA=GPIO21, SCL=GPIO22
 *    - MPU-9250 (I2C): SDA=GPIO21, SCL=GPIO22
 *    - Reed Switch: GPIO4 (INPUT_PULLUP)
 *    - Voltage ADC: GPIO34
 *    - Buzzer: GPIO25
 *    - Alert LED: GPIO26
 *
 *  For demo without sensors, set USE_MOCK_DATA to true.
 * ============================================================
 */

#include "edge_model.h"

// ── Configuration ───────────────────────────
#define USE_MOCK_DATA     true     // Set to false when real sensors are wired
#define SERIAL_BAUD       115200
#define READING_INTERVAL  500      // ms between readings
#define BUZZER_DURATION   200      // ms buzzer pulse on tamper

// ── Pin Definitions ─────────────────────────
#define REED_SWITCH_PIN   4
#define VOLTAGE_ADC_PIN   34

// ── Mock Data Scenarios ─────────────────────
// Cycle through these to demonstrate different attack detections
struct MockScenario {
    const char* name;
    float features[EDGE_NUM_FEATURES];
};

const MockScenario MOCK_SCENARIOS[] = {
    // Normal operation
    {
        "Normal Operation",
        {45.0f, 5.0f, 0.05f, 1.0f, 30.0f, 1.0f, 1.0f, 0.0f}
    },
    // Enclosure breach (reed switch open)
    {
        "Enclosure Breach",
        {46.0f, 5.0f, 0.04f, 0.8f, 30.5f, 0.0f, 1.0f, 0.0f}
    },
    // Rogue component (current spike + vibration)
    {
        "Rogue Component Attack",
        {220.0f, 4.6f, 1.2f, 5.0f, 31.0f, 1.0f, 1.0f, 0.0f}
    },
    // Firmware tampering
    {
        "Firmware Tampering",
        {44.0f, 5.0f, 0.03f, 1.2f, 29.5f, 1.0f, 0.0f, 0.0f}
    },
    // Unauthorized wireless
    {
        "Unauthorized RF Signal",
        {47.0f, 5.0f, 0.06f, 0.9f, 30.0f, 1.0f, 1.0f, 1.0f}
    },
    // Unauthorized movement
    {
        "Unauthorized Movement",
        {45.0f, 5.0f, 0.4f, 80.0f, 30.0f, 1.0f, 1.0f, 0.0f}
    },
};

const int NUM_SCENARIOS = sizeof(MOCK_SCENARIOS) / sizeof(MOCK_SCENARIOS[0]);
int current_scenario = 0;

// ── Timing ──────────────────────────────────
unsigned long last_reading_time = 0;
unsigned long scenario_change_time = 0;
const unsigned long SCENARIO_DURATION = 5000;  // 5 seconds per scenario


void setup() {
    Serial.begin(SERIAL_BAUD);
    while (!Serial) { delay(10); }

    // Pin setup
    pinMode(BUZZER_PIN, OUTPUT);
    pinMode(ALERT_LED_PIN, OUTPUT);
    pinMode(REED_SWITCH_PIN, INPUT_PULLUP);

    // Startup indicator
    digitalWrite(ALERT_LED_PIN, HIGH);
    delay(200);
    digitalWrite(ALERT_LED_PIN, LOW);

    Serial.println();
    Serial.println("============================================================");
    Serial.println("  SecureAttest — Edge AI Demo");
    Serial.println("  On-Device Tamper Classification (ESP32-S3)");
    Serial.println("============================================================");
    Serial.println();

    if (USE_MOCK_DATA) {
        Serial.println("[MODE] Using mock data — cycling through attack scenarios");
        Serial.println("[INFO] Set USE_MOCK_DATA to false for real sensor input");
    } else {
        Serial.println("[MODE] Using real sensor input");
    }

    Serial.println();
    scenario_change_time = millis();
}


void read_sensors(float features[EDGE_NUM_FEATURES]) {
    if (USE_MOCK_DATA) {
        // Copy mock scenario features
        memcpy(features, MOCK_SCENARIOS[current_scenario].features,
               sizeof(float) * EDGE_NUM_FEATURES);
        return;
    }

    // ── Real Sensor Reads ─────────────────────
    // TODO: Replace with actual I2C reads for INA226 and MPU-9250

    // INA226 current (placeholder — replace with Wire.h I2C read)
    features[FEAT_CURRENT_MA] = 45.0f;

    // Voltage from ADC
    int adc_raw = analogRead(VOLTAGE_ADC_PIN);
    features[FEAT_VOLTAGE_V] = (adc_raw / 4095.0f) * 3.3f * 2.0f;  // Voltage divider

    // MPU-9250 IMU (placeholder — replace with Wire.h I2C read)
    features[FEAT_IMU_ACCEL] = 0.05f;
    features[FEAT_IMU_GYRO] = 1.0f;

    // Temperature (placeholder — from IMU or dedicated sensor)
    features[FEAT_TEMPERATURE] = 30.0f;

    // Reed switch (GPIO digital read, active LOW with pullup)
    features[FEAT_REED_SWITCH] = digitalRead(REED_SWITCH_PIN) ? 1.0f : 0.0f;

    // Firmware hash (checked once at boot, assumed OK for now)
    features[FEAT_HASH_OK] = 1.0f;

    // RF flag (placeholder — ESP32 #2 scanner result via UART)
    features[FEAT_RF_FLAG] = 0.0f;
}


void alert_tamper(int class_id) {
    // Activate buzzer and LED
    digitalWrite(ALERT_LED_PIN, HIGH);
    digitalWrite(BUZZER_PIN, HIGH);
    delay(BUZZER_DURATION);
    digitalWrite(BUZZER_PIN, LOW);
    // LED stays on until next normal reading
}


void clear_alert() {
    digitalWrite(ALERT_LED_PIN, LOW);
    digitalWrite(BUZZER_PIN, LOW);
}


void loop() {
    unsigned long now = millis();

    // ── Cycle mock scenarios ──────────────────
    if (USE_MOCK_DATA && (now - scenario_change_time >= SCENARIO_DURATION)) {
        current_scenario = (current_scenario + 1) % NUM_SCENARIOS;
        scenario_change_time = now;
        Serial.println();
        Serial.print(">>> Switching to scenario: ");
        Serial.println(MOCK_SCENARIOS[current_scenario].name);
        Serial.println();
    }

    // ── Periodic sensor read + classify ───────
    if (now - last_reading_time >= READING_INTERVAL) {
        last_reading_time = now;

        float features[EDGE_NUM_FEATURES];
        read_sensors(features);

        // ── EDGE AI INFERENCE ─────────────────
        unsigned long t_start = micros();
        int class_id = edge_classify(features);
        unsigned long t_end = micros();
        unsigned long inference_us = t_end - t_start;

        int tampered = edge_is_tampered(class_id);
        const char* class_name = edge_class_name(class_id);

        // ── Output Results ────────────────────
        Serial.print("[EDGE] ");
        if (tampered) {
            Serial.print("⚠ TAMPER: ");
        } else {
            Serial.print("✓ OK: ");
        }
        Serial.print(class_name);
        Serial.print("  |  Inference: ");
        Serial.print(inference_us);
        Serial.print(" µs");

        // Print key sensor values
        Serial.print("  |  I=");
        Serial.print(features[FEAT_CURRENT_MA], 1);
        Serial.print("mA  V=");
        Serial.print(features[FEAT_VOLTAGE_V], 2);
        Serial.print("V  IMU=");
        Serial.print(features[FEAT_IMU_ACCEL], 2);
        Serial.println("g");

        // ── Alert Logic ───────────────────────
        if (tampered) {
            alert_tamper(class_id);
        } else {
            clear_alert();
        }

        // ── Also output as JSON (for serial_reader.py) ──
        Serial.print("{\"edge_class_id\":");
        Serial.print(class_id);
        Serial.print(",\"edge_class_name\":\"");
        Serial.print(class_name);
        Serial.print("\",\"edge_tampered\":");
        Serial.print(tampered ? "true" : "false");
        Serial.print(",\"inference_us\":");
        Serial.print(inference_us);
        Serial.println("}");
    }
}
