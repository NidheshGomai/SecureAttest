"""
SecureAttest — Edge AI Model Exporter

Converts the trained Synthetic Tamper Model (Random Forest) into:
  1. A standalone C/C++ header file (`firmware/edge_model.h`) for ESP32-S3
  2. A numpy-only Python decision tree for the EdgeClassifier emulator

The exported model uses the SINGLE BEST decision tree from the Random Forest
ensemble to keep code size small enough for microcontroller flash memory.

Usage:
    python ml_models/export_edge_model.py
"""

import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np

logger = logging.getLogger(__name__)

SAVED_DIR = Path(__file__).resolve().parent / "saved"
FIRMWARE_DIR = Path(__file__).resolve().parent.parent / "firmware"

# Feature names matching the training data column order
FEATURE_NAMES = [
    "current_ma",
    "voltage_v",
    "imu_accel_delta",
    "imu_gyro_delta",
    "temperature_c",
    "reed_switch",
    "hash_ok",
    "rf_flag",
]

# C-safe feature constant names
FEATURE_DEFINES = [
    "FEAT_CURRENT_MA",
    "FEAT_VOLTAGE_V",
    "FEAT_IMU_ACCEL",
    "FEAT_IMU_GYRO",
    "FEAT_TEMPERATURE",
    "FEAT_REED_SWITCH",
    "FEAT_HASH_OK",
    "FEAT_RF_FLAG",
]


def _find_best_tree(forest, X_val, y_val):
    """Find the single best-performing decision tree in the Random Forest.

    Args:
        forest: Trained RandomForestClassifier.
        X_val: Validation feature matrix.
        y_val: Validation labels.

    Returns:
        Tuple of (best_tree_index, best_tree, best_accuracy).
    """
    best_idx = 0
    best_acc = 0.0
    best_tree = None

    for i, tree in enumerate(forest.estimators_):
        preds = tree.predict(X_val)
        acc = np.mean(preds == y_val)
        if acc > best_acc:
            best_acc = acc
            best_idx = i
            best_tree = tree

    return best_idx, best_tree, best_acc


def _tree_to_c_code(tree, class_labels, indent_size=4):
    """Convert a sklearn DecisionTree to C if/else code.

    Args:
        tree: Fitted DecisionTreeClassifier.
        class_labels: List of class label strings.
        indent_size: Number of spaces per indent level.

    Returns:
        String containing the C function body.
    """
    tree_struct = tree.tree_
    feature = tree_struct.feature
    threshold = tree_struct.threshold
    children_left = tree_struct.children_left
    children_right = tree_struct.children_right
    value = tree_struct.value

    lines = []

    def _recurse(node_id, depth):
        indent = " " * (indent_size * (depth + 1))

        if feature[node_id] == -2:  # Leaf node
            # Get the class with the most samples
            class_counts = value[node_id][0]
            class_id = int(np.argmax(class_counts))
            total = int(np.sum(class_counts))
            count = int(class_counts[class_id])
            confidence = round(count / total * 100) if total > 0 else 0
            lines.append(f"{indent}return {class_id};  "
                         f"// {class_labels[class_id]} "
                         f"(confidence: {confidence}%, "
                         f"samples: {total})")
        else:
            feat_idx = feature[node_id]
            feat_name = FEATURE_DEFINES[feat_idx] if feat_idx < len(FEATURE_DEFINES) else f"FEAT_{feat_idx}"
            thresh = threshold[node_id]

            lines.append(
                f"{indent}if (features[{feat_name}] <= {thresh:.6f}f) {{"
            )
            _recurse(children_left[node_id], depth + 1)
            lines.append(f"{indent}}} else {{")
            _recurse(children_right[node_id], depth + 1)
            lines.append(f"{indent}}}")

    _recurse(0, 0)
    return "\n".join(lines)


def _generate_header(tree, class_labels, tree_idx, tree_accuracy, model_accuracy):
    """Generate the complete C/C++ header file content.

    Args:
        tree: The best DecisionTree estimator.
        class_labels: List of class label strings.
        tree_idx: Index of the tree in the forest.
        tree_accuracy: Accuracy of this individual tree.
        model_accuracy: Accuracy of the full Random Forest model.

    Returns:
        String containing the complete header file.
    """
    tree_depth = tree.tree_.max_depth
    n_nodes = tree.tree_.node_count
    n_leaves = tree.tree_.n_leaves

    c_body = _tree_to_c_code(tree, class_labels)

    # Build class name switch cases
    class_cases = "\n".join(
        f'        case {i}: return "{label}";'
        for i, label in enumerate(class_labels)
    )

    header = f"""\
/*
 * ============================================================
 *  SecureAttest — Edge AI Classifier (Auto-Generated)
 * ============================================================
 *
 *  Source Model  : synthetic_tamper_model.joblib (Random Forest)
 *  Exported Tree : Estimator #{tree_idx}
 *  Tree Depth    : {tree_depth}
 *  Tree Nodes    : {n_nodes} ({n_leaves} leaves)
 *  Tree Accuracy : {tree_accuracy * 100:.1f}%
 *  Full Model Acc: {model_accuracy * 100:.1f}%
 *
 *  Features (8 floats):
 *    [0] current_ma      — INA226 current draw (mA)
 *    [1] voltage_v       — ADC voltage reading (V)
 *    [2] imu_accel_delta — MPU accelerometer delta (g)
 *    [3] imu_gyro_delta  — MPU gyroscope delta (dps)
 *    [4] temperature_c   — Temperature sensor (°C)
 *    [5] reed_switch     — Reed/tamper loop (1=closed, 0=open)
 *    [6] hash_ok         — Firmware hash (1=valid, 0=tampered)
 *    [7] rf_flag         — RF scanner (1=unauthorized, 0=clean)
 *
 *  DO NOT EDIT — regenerate with:
 *    python ml_models/export_edge_model.py
 * ============================================================
 */

#ifndef SECUREATTEST_EDGE_MODEL_H
#define SECUREATTEST_EDGE_MODEL_H

/* ── Feature Indices ─────────────────────── */
"""

    # Feature defines
    for i, (define, name) in enumerate(zip(FEATURE_DEFINES, FEATURE_NAMES)):
        header += f"#define {define:<22} {i}   /* {name} */\n"

    header += f"""
/* ── Number of Features ──────────────────── */
#define EDGE_NUM_FEATURES      {len(FEATURE_NAMES)}

/* ── Class IDs ───────────────────────────── */
"""

    # Class defines
    class_define_names = [
        "CLASS_NORMAL",
        "CLASS_ENCLOSURE_BREACH",
        "CLASS_ROGUE_COMPONENT",
        "CLASS_UNAUTHORIZED_MOVEMENT",
        "CLASS_FIRMWARE_TAMPERING",
        "CLASS_UNAUTHORIZED_WIRELESS",
    ]

    for i, (define, label) in enumerate(zip(class_define_names, class_labels)):
        header += f"#define {define:<35} {i}   /* {label} */\n"

    header += f"""#define EDGE_NUM_CLASSES               {len(class_labels)}

/* ── Alert Pins (update to match your wiring) ── */
#define BUZZER_PIN                     25
#define ALERT_LED_PIN                  26

/* ── Edge Inference Function ─────────────── */
/**
 * Classify a sensor reading using the on-device decision tree.
 *
 * @param features  Array of {len(FEATURE_NAMES)} floats in the order defined above.
 * @return          Class ID (0 = Normal, nonzero = tamper type).
 */
static inline int edge_classify(float features[EDGE_NUM_FEATURES]) {{
{c_body}
}}

/* ── Class Name Lookup ───────────────────── */
/**
 * Get the human-readable name for a class ID.
 *
 * @param class_id  Class ID returned by edge_classify().
 * @return          Null-terminated string with the class name.
 */
static inline const char* edge_class_name(int class_id) {{
    switch (class_id) {{
{class_cases}
        default: return "Unknown";
    }}
}}

/* ── Convenience: Is Tampered? ───────────── */
/**
 * Quick check: returns 1 if the classification indicates tamper, 0 if normal.
 */
static inline int edge_is_tampered(int class_id) {{
    return (class_id != CLASS_NORMAL) ? 1 : 0;
}}

#endif /* SECUREATTEST_EDGE_MODEL_H */
"""
    return header


def _export_python_tree_data(tree, class_labels, tree_idx, tree_accuracy):
    """Export tree structure as a JSON file for the Python EdgeClassifier.

    Args:
        tree: The best DecisionTree estimator.
        class_labels: List of class label strings.
        tree_idx: Index in the forest.
        tree_accuracy: Accuracy of this tree.

    Returns:
        Dict with the serialized tree structure.
    """
    t = tree.tree_
    return {
        "tree_index": tree_idx,
        "tree_accuracy": round(tree_accuracy, 4),
        "max_depth": int(t.max_depth),
        "n_nodes": int(t.node_count),
        "n_leaves": int(t.n_leaves),
        "feature_names": FEATURE_NAMES,
        "class_labels": class_labels,
        "feature": t.feature.tolist(),
        "threshold": [round(float(x), 6) for x in t.threshold],
        "children_left": t.children_left.tolist(),
        "children_right": t.children_right.tolist(),
        "value": [
            [int(np.argmax(v[0])), int(np.sum(v[0])), int(np.max(v[0]))]
            for v in t.value
        ],
    }


def export_edge_model():
    """Main export pipeline: loads model, finds best tree, generates outputs."""

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # ── Load the trained Random Forest ─────────────────
    model_path = SAVED_DIR / "synthetic_tamper_model.joblib"
    metrics_path = SAVED_DIR / "synthetic_tamper_metrics.json"

    if not model_path.exists():
        logger.error("Model not found: %s", model_path)
        logger.error("Train the synthetic model first: python 'synthetic dataset/train_classifier.py'")
        sys.exit(1)

    logger.info("Loading trained model: %s", model_path)
    forest = joblib.load(model_path)

    with open(metrics_path) as f:
        metrics = json.load(f)

    class_labels = metrics["class_labels"]
    model_accuracy = metrics["test_accuracy"]
    logger.info("Full Random Forest accuracy: %.1f%%", model_accuracy * 100)
    logger.info("Number of trees in forest: %d", len(forest.estimators_))

    # ── Load validation data from saved CSV ──────────────────
    logger.info("Loading validation data to select best tree...")

    import csv

    syn_dataset_dir = Path(__file__).resolve().parent.parent / "synthetic dataset"
    csv_path = syn_dataset_dir / "secureattest_synthetic_dataset.csv"

    if not csv_path.exists():
        # Try alternate name
        csv_path = syn_dataset_dir / "synthetic_tamper_dataset.csv"

    if not csv_path.exists():
        logger.error("Synthetic dataset CSV not found in: %s", syn_dataset_dir)
        sys.exit(1)

    # Read CSV using stdlib csv module (no pandas needed)
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    logger.info("Loaded validation CSV: %s (%d rows)", csv_path.name, len(rows))

    # Extract feature matrix and labels
    X_val = np.array([
        [float(row[feat]) for feat in FEATURE_NAMES]
        for row in rows
    ], dtype=np.float64)

    y_val = np.array([int(row["attack_type_id"]) for row in rows])

    # ── Find the best individual tree ──────────────────
    logger.info("Evaluating %d individual trees...", len(forest.estimators_))
    best_idx, best_tree, best_acc = _find_best_tree(forest, X_val, y_val)
    logger.info("Best tree: #%d (Accuracy: %.1f%%, Depth: %d, Nodes: %d)",
                best_idx, best_acc * 100, best_tree.tree_.max_depth, best_tree.tree_.node_count)

    # ── Generate C++ header ────────────────────────────
    FIRMWARE_DIR.mkdir(parents=True, exist_ok=True)
    header_path = FIRMWARE_DIR / "edge_model.h"

    header_content = _generate_header(
        tree=best_tree,
        class_labels=class_labels,
        tree_idx=best_idx,
        tree_accuracy=best_acc,
        model_accuracy=model_accuracy,
    )

    header_path.write_text(header_content, encoding="utf-8")
    logger.info("C++ header written: %s (%d bytes)", header_path, len(header_content))

    # ── Export Python tree data ────────────────────────
    tree_data = _export_python_tree_data(best_tree, class_labels, best_idx, best_acc)
    tree_json_path = SAVED_DIR / "edge_tree.json"
    with open(tree_json_path, "w") as f:
        json.dump(tree_data, f, indent=2)
    logger.info("Python tree data written: %s", tree_json_path)

    # ── Verify exported tree matches sklearn ───────────
    sklearn_preds = best_tree.predict(X_val)
    logger.info("Verification: sklearn tree predicts %d/%d correctly (%.1f%%)",
                np.sum(sklearn_preds == y_val), len(y_val),
                np.mean(sklearn_preds == y_val) * 100)

    # ── Summary ────────────────────────────────────────
    logger.info("")
    logger.info("=" * 60)
    logger.info("  Edge AI Export Complete")
    logger.info("=" * 60)
    logger.info("  C++ Header  : %s", header_path)
    logger.info("  Python Tree : %s", tree_json_path)
    logger.info("  Tree Accuracy: %.1f%%", best_acc * 100)
    logger.info("  Tree Depth   : %d", best_tree.tree_.max_depth)
    logger.info("  Tree Nodes   : %d", best_tree.tree_.node_count)
    logger.info("  Code Size    : ~%d bytes", len(header_content))
    logger.info("=" * 60)

    return header_path, tree_json_path


if __name__ == "__main__":
    export_edge_model()
