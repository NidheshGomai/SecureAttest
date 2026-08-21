"""
SecureAttest — Synthetic Tamper-Detection Dataset Generator
=============================================================

Generates labeled, time-windowed sensor data mimicking SecureAttest's
sensor stack (current, voltage, IMU accel/gyro delta, temperature,
reed switch, firmware hash, RF flag) across 6 classes:

    0 - Normal Operation
    1 - Enclosure Breach
    2 - Rogue Component / Electrical Tampering  (correlated: current + IMU)
    3 - Unauthorized Movement
    4 - Firmware Tampering
    5 - Unauthorized Wireless Signal

Each "episode" = one continuous tamper (or normal) event, made up of
consecutive rows (a short time window), so that train/val/test splits
can be done by episode (no leakage) rather than by individual row.

Baseline/shift parameters are documented in generation_config.json so
they can be cited directly in the project report/whitepaper.
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path

RNG_SEED = 42
rng = np.random.default_rng(RNG_SEED)

OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR.mkdir(exist_ok=True)

SAMPLE_INTERVAL_SEC = 0.2  # 200ms between readings

CLASSES = {
    0: "Normal Operation",
    1: "Enclosure Breach",
    2: "Rogue Component / Electrical Tampering",
    3: "Unauthorized Movement",
    4: "Firmware Tampering",
    5: "Unauthorized Wireless Signal",
}

# ---------------------------------------------------------------------
# Per-class generation config.
# Baseline current/voltage loosely calibrated against typical small
# embedded-device draw; IMU deltas loosely calibrated against WISDM-style
# accelerometer variance (still vs. active motion); current-anomaly
# magnitude loosely calibrated against SGCC-style theft-vs-normal
# consumption deviation. All values are illustrative synthetic
# parameters, not measured from real hardware.
# ---------------------------------------------------------------------
CONFIG = {
    "sample_interval_sec": SAMPLE_INTERVAL_SEC,
    "n_episodes_per_class": 60,       # episodes per class
    "episode_len_range": [15, 40],    # rows per episode (3-8 sec @200ms)
    "classes": {
        "0": {
            "name": "Normal Operation",
            "current_ma": {"mean": 200, "std": 5},
            "voltage_v": {"mean": 5.0, "std": 0.03},
            "imu_accel_delta": {"mean": 0.02, "std": 0.01},
            "imu_gyro_delta": {"mean": 0.02, "std": 0.01},
            "temperature_c": {"mean": 28, "std": 0.5},
            "reed_switch": 0.0,   # probability of =1 (breach)
            "hash_ok": 1.0,       # probability of hash matching
            "rf_flag": 0.0,       # probability of unauthorized signal
        },
        "1": {
            "name": "Enclosure Breach",
            "current_ma": {"mean": 200, "std": 5},
            "voltage_v": {"mean": 5.0, "std": 0.03},
            "imu_accel_delta": {"mean": 0.05, "std": 0.02},
            "imu_gyro_delta": {"mean": 0.03, "std": 0.01},
            "temperature_c": {"mean": 28, "std": 0.5},
            "reed_switch": 1.0,
            "hash_ok": 1.0,
            "rf_flag": 0.0,
        },
        "2": {
            "name": "Rogue Component / Electrical Tampering",
            # correlated shift: current spikes AND vibration rises together
            "current_ma": {"mean": 250, "std": 8},
            "voltage_v": {"mean": 5.15, "std": 0.05},
            "imu_accel_delta": {"mean": 0.35, "std": 0.08},
            "imu_gyro_delta": {"mean": 0.05, "std": 0.02},
            "temperature_c": {"mean": 28.5, "std": 0.5},
            "reed_switch": 0.0,
            "hash_ok": 1.0,
            "rf_flag": 0.0,
            "correlated_pair": ["current_ma", "imu_accel_delta"],
        },
        "3": {
            "name": "Unauthorized Movement",
            "current_ma": {"mean": 202, "std": 5},
            "voltage_v": {"mean": 5.0, "std": 0.03},
            "imu_accel_delta": {"mean": 0.45, "std": 0.10},
            "imu_gyro_delta": {"mean": 0.40, "std": 0.10},
            "temperature_c": {"mean": 28, "std": 0.5},
            "reed_switch": 0.0,
            "hash_ok": 1.0,
            "rf_flag": 0.0,
        },
        "4": {
            "name": "Firmware Tampering",
            "current_ma": {"mean": 205, "std": 6},
            "voltage_v": {"mean": 5.0, "std": 0.03},
            "imu_accel_delta": {"mean": 0.02, "std": 0.01},
            "imu_gyro_delta": {"mean": 0.02, "std": 0.01},
            "temperature_c": {"mean": 28, "std": 0.5},
            "reed_switch": 0.0,
            "hash_ok": 0.0,
            "rf_flag": 0.0,
        },
        "5": {
            "name": "Unauthorized Wireless Signal",
            "current_ma": {"mean": 201, "std": 5},
            "voltage_v": {"mean": 5.0, "std": 0.03},
            "imu_accel_delta": {"mean": 0.02, "std": 0.01},
            "imu_gyro_delta": {"mean": 0.02, "std": 0.01},
            "temperature_c": {"mean": 28, "std": 0.5},
            "reed_switch": 0.0,
            "hash_ok": 1.0,
            "rf_flag": 1.0,
        },
    },
}


def generate_episode(class_id: int, episode_id: int, start_ts: float) -> pd.DataFrame:
    """Generate one episode (contiguous window of rows) for a given class."""
    cfg = CONFIG["classes"][str(class_id)]
    ep_len = rng.integers(CONFIG["episode_len_range"][0], CONFIG["episode_len_range"][1] + 1)

    rows = []
    for i in range(ep_len):
        row = {
            "timestamp": start_ts + i * SAMPLE_INTERVAL_SEC,
            "episode_id": episode_id,
        }

        # Handle correlated multi-sensor classes (e.g. class 2: current + IMU together)
        if "correlated_pair" in cfg:
            # shared latent "severity" factor drives both signals together
            severity = rng.normal(1.0, 0.15)
            for sensor in ["current_ma", "voltage_v", "imu_accel_delta",
                           "imu_gyro_delta", "temperature_c"]:
                mean = cfg[sensor]["mean"]
                std = cfg[sensor]["std"]
                if sensor in cfg["correlated_pair"]:
                    row[sensor] = float(mean * severity + rng.normal(0, std * 0.3))
                else:
                    row[sensor] = float(rng.normal(mean, std))
        else:
            for sensor in ["current_ma", "voltage_v", "imu_accel_delta",
                           "imu_gyro_delta", "temperature_c"]:
                mean = cfg[sensor]["mean"]
                std = cfg[sensor]["std"]
                row[sensor] = float(rng.normal(mean, std))

        # Add flag noise so classes aren't perfectly separable by a single
        # boolean lookup (real sensors have false positives/negatives;
        # this also forces the model to actually fuse multiple signals).
        FLAG_NOISE = 0.06  # ~6% chance a flag reads opposite to its "true" class state
        def noisy_flag(true_prob):
            actual = rng.random() < true_prob
            if rng.random() < FLAG_NOISE:
                actual = not actual
            return int(actual)

        row["reed_switch"] = noisy_flag(cfg["reed_switch"])
        row["hash_ok"] = noisy_flag(cfg["hash_ok"])
        row["rf_flag"] = noisy_flag(cfg["rf_flag"])
        row["attack_type_id"] = class_id
        row["attack_type"] = CLASSES[class_id]

        rows.append(row)

    return pd.DataFrame(rows)


def generate_dataset() -> pd.DataFrame:
    episodes = []
    episode_id = 0
    ts_cursor = 0.0

    n_per_class = CONFIG["n_episodes_per_class"]

    for class_id in CLASSES:
        for _ in range(n_per_class):
            ep_df = generate_episode(class_id, episode_id, ts_cursor)
            episodes.append(ep_df)
            ts_cursor += len(ep_df) * SAMPLE_INTERVAL_SEC + rng.uniform(1, 5)  # gap between episodes
            episode_id += 1

    full_df = pd.concat(episodes, ignore_index=True)
    return full_df


def split_by_episode(df: pd.DataFrame, train_frac=0.7, val_frac=0.15):
    """Split by episode_id (not row) to avoid leakage across train/val/test."""
    episode_ids = df["episode_id"].unique()
    rng.shuffle(episode_ids)

    n = len(episode_ids)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_ids = set(episode_ids[:n_train])
    val_ids = set(episode_ids[n_train:n_train + n_val])
    test_ids = set(episode_ids[n_train + n_val:])

    def label(eid):
        if eid in train_ids:
            return "train"
        elif eid in val_ids:
            return "val"
        else:
            return "test"

    df = df.copy()
    df["split"] = df["episode_id"].apply(label)
    return df


if __name__ == "__main__":
    df = generate_dataset()
    df = split_by_episode(df)

    # Reorder columns
    cols = ["episode_id", "timestamp", "current_ma", "voltage_v",
            "imu_accel_delta", "imu_gyro_delta", "temperature_c",
            "reed_switch", "hash_ok", "rf_flag",
            "attack_type_id", "attack_type", "split"]
    df = df[cols]

    csv_path = OUTPUT_DIR / "secureattest_synthetic_dataset.csv"
    df.to_csv(csv_path, index=False)

    config_path = OUTPUT_DIR / "generation_config.json"
    with open(config_path, "w") as f:
        json.dump(CONFIG, f, indent=2)

    print(f"Generated {len(df)} rows across {df['episode_id'].nunique()} episodes.")
    print(f"Class distribution (rows):")
    print(df["attack_type"].value_counts())
    print(f"\nSplit distribution (episodes):")
    print(df.groupby("split")["episode_id"].nunique())
    print(f"\nSaved to: {csv_path}")
    print(f"Config saved to: {config_path}")
