
import os
import csv
import json
import numpy as np
import tensorflow as tf
import tifffile as tiff
from pathlib import Path
from datetime import datetime

# ============================================================
# CONFIGURATION
# ============================================================

SCENARIO_THRESHOLD = 0.5

IGNITION_DIR = Path("dataset/Ignition_points")
GROUND_TRUTH_DIR = Path("dataset/Burned area")
OUTPUT_DIR = Path("results_linux/all_scenarios")

PREDICTION_DIR = OUTPUT_DIR / "predictions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

IGNITION_SUFFIX = "__Ignition.tif"
GROUND_TRUTH_SUFFIX = "__Crown Fire Activity.tif"

# ============================================================
# GPU CONFIGURATION
# ============================================================

gpus = tf.config.list_physical_devices("GPU")

if not gpus:
    raise RuntimeError("No GPU detected. Stopping evaluation.")

for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

print("GPU:", gpus[0].name)

# ============================================================
# MATCH SCENARIOS BY FILENAME
# ============================================================

ignition_files = {}

for path in IGNITION_DIR.glob("*.tif"):
    if path.name.endswith(IGNITION_SUFFIX):
        key = path.name[:-len(IGNITION_SUFFIX)]
        ignition_files[key] = path

ground_truth_files = {}

for path in GROUND_TRUTH_DIR.glob("*.tif"):
    if path.name.endswith(GROUND_TRUTH_SUFFIX):
        key = path.name[:-len(GROUND_TRUTH_SUFFIX)]
        ground_truth_files[key] = path

ignition_keys = set(ignition_files)
ground_truth_keys = set(ground_truth_files)

missing_ground_truth = ignition_keys - ground_truth_keys
missing_ignition = ground_truth_keys - ignition_keys

print("\n========== DATASET CHECK ==========")
print("Ignition scenarios:", len(ignition_files))
print("Ground-truth scenarios:", len(ground_truth_files))
print("Matched scenarios:", len(ignition_keys & ground_truth_keys))
print("Missing ground truth:", len(missing_ground_truth))
print("Missing ignition:", len(missing_ignition))

if missing_ground_truth or missing_ignition:
    raise RuntimeError(
        "Scenario matching failed. Check the filenames before proceeding."
    )

scenario_keys = sorted(ignition_keys)

if len(scenario_keys) != 1217:
    raise RuntimeError(
        f"Expected 1217 scenarios, found {len(scenario_keys)}."
    )

# ============================================================
# LOAD PRETRAINED MODEL
# ============================================================

print("\nLoading pretrained CNN...")

model = tf.keras.models.load_model(
    "Prediction_model.h5",
    compile=False
)

print("Model loaded.")
print("Input shapes:", model.input_shape)
print("Output shape:", model.output_shape)

# ============================================================
# LOAD AND NORMALIZE FIXED ENVIRONMENTAL INPUT
# ============================================================

print("\nLoading environmental raster...")

fixed = tiff.imread("GeoTiff120.tif")
fixed = fixed[:, :-1, :].astype(np.float32)

# Original preprocessing
fixed[fixed == -9999] = 0

normalized = np.zeros_like(fixed, dtype=np.float32)

for i in range(fixed.shape[2]):
    layer = fixed[:, :, i]
    min_val = np.min(layer)
    max_val = np.max(layer)

    if max_val != min_val:
        normalized[:, :, i] = (
            (layer - min_val) / (max_val - min_val)
        )

fixed_input = normalized[np.newaxis, ...]

print("Fixed input shape:", fixed_input.shape)

# ============================================================
# EVALUATION FUNCTION
# ============================================================

def calculate_metrics(prediction, ground_truth):

    actual = ground_truth > 0
    predicted = prediction >= SCENARIO_THRESHOLD

    TP = int(np.sum(actual & predicted))
    FP = int(np.sum(~actual & predicted))
    FN = int(np.sum(actual & ~predicted))
    TN = int(np.sum(~actual & ~predicted))

    precision = TP / (TP + FP) if TP + FP else 0.0
    recall = TP / (TP + FN) if TP + FN else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    iou = (
        TP / (TP + FP + FN)
        if TP + FP + FN else 0.0
    )

    accuracy = (
        (TP + TN) / (TP + TN + FP + FN)
        if TP + TN + FP + FN else 0.0
    )

    return {
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "TN": TN,
        "actual_fire_pixels": int(np.sum(actual)),
        "predicted_fire_pixels": int(np.sum(predicted)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "accuracy": accuracy,
        "raw_min": float(np.min(prediction)),
        "raw_max": float(np.max(prediction))
    }


# ============================================================
# RUN ALL SCENARIOS
# ============================================================

results = []
failures = []

total = len(scenario_keys)

print("\n========== STARTING EVALUATION ==========")
print("Total scenarios:", total)
print("Threshold:", SCENARIO_THRESHOLD)
print("Predictions will be saved individually.")
print()

for index, scenario in enumerate(scenario_keys, start=1):

    try:
        ignition_path = ignition_files[scenario]
        ground_truth_path = ground_truth_files[scenario]

        # Load rasters
        ignition = tiff.imread(ignition_path).astype(np.float32)
        ground_truth = tiff.imread(ground_truth_path).astype(np.float32)

        # Original preprocessing
        ignition[ignition == -9999] = 0
        ground_truth[ground_truth == -9999] = 0

        # Remove final column
        ignition = ignition[:, :-1]
        ground_truth = ground_truth[:, :-1]

        if ignition.shape != (464, 516):
            raise ValueError(
                f"Unexpected ignition shape: {ignition.shape}"
            )

        if ground_truth.shape != (464, 516):
            raise ValueError(
                f"Unexpected ground-truth shape: {ground_truth.shape}"
            )

        ignition_input = ignition[np.newaxis, :, :, np.newaxis]

        # Run inference on GPU
        with tf.device("/GPU:0"):
            prediction_tensor = model(
                [fixed_input, ignition_input],
                training=False
            )

        prediction = np.squeeze(
            prediction_tensor.numpy()
        )

        # Calculate metrics
        metrics = calculate_metrics(
            prediction,
            ground_truth
        )

        metrics["scenario"] = scenario
        metrics["threshold"] = SCENARIO_THRESHOLD

        results.append(metrics)

        # Save individual prediction
        prediction_path = (
            PREDICTION_DIR / f"{scenario}_prediction.tif"
        )

        tiff.imwrite(
            prediction_path,
            prediction.astype(np.float32)
        )

        # Progress report
        if index % 25 == 0 or index == 1 or index == total:
            print(
                f"[{index}/{total}] {scenario} | "
                f"F1={metrics['f1']:.4f} | "
                f"IoU={metrics['iou']:.4f}"
            )

    except Exception as error:

        failures.append({
            "scenario": scenario,
            "error": str(error)
        })

        print(
            f"[ERROR] {scenario}: {error}"
        )

# ============================================================
# SAVE PER-SCENARIO CSV
# ============================================================

csv_path = OUTPUT_DIR / "all_scenario_metrics.csv"

if results:

    fieldnames = list(results[0].keys())

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(results)

# ============================================================
# CALCULATE OVERALL RESULTS
# ============================================================

if results:

    metric_names = [
        "precision",
        "recall",
        "f1",
        "iou",
        "accuracy"
    ]

    macro = {}

    for metric in metric_names:
        values = [row[metric] for row in results]

        macro[metric] = {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "std": float(np.std(values))
        }

    # Micro-averaged metrics from total confusion counts
    total_TP = sum(row["TP"] for row in results)
    total_FP = sum(row["FP"] for row in results)
    total_FN = sum(row["FN"] for row in results)
    total_TN = sum(row["TN"] for row in results)

    micro_precision = (
        total_TP / (total_TP + total_FP)
        if total_TP + total_FP else 0.0
    )

    micro_recall = (
        total_TP / (total_TP + total_FN)
        if total_TP + total_FN else 0.0
    )

    micro_f1 = (
        2 * micro_precision * micro_recall /
        (micro_precision + micro_recall)
        if micro_precision + micro_recall else 0.0
    )

    micro_iou = (
        total_TP / (total_TP + total_FP + total_FN)
        if total_TP + total_FP + total_FN else 0.0
    )

    micro_accuracy = (
        (total_TP + total_TN) /
        (total_TP + total_FP + total_FN + total_TN)
    )

    ordered = sorted(
        results,
        key=lambda row: row["f1"]
    )

    summary = {
        "evaluation_date": datetime.now().isoformat(),
        "model": "Prediction_model.h5",
        "threshold": SCENARIO_THRESHOLD,
        "total_matched_scenarios": total,
        "successfully_evaluated": len(results),
        "failed_scenarios": len(failures),
        "macro_metrics": macro,
        "micro_metrics": {
            "precision": micro_precision,
            "recall": micro_recall,
            "f1": micro_f1,
            "iou": micro_iou,
            "accuracy": micro_accuracy
        },
        "total_confusion_counts": {
            "TP": total_TP,
            "FP": total_FP,
            "FN": total_FN,
            "TN": total_TN
        },
        "best_5_scenarios_by_f1": [
            {
                "scenario": row["scenario"],
                "f1": row["f1"],
                "iou": row["iou"]
            }
            for row in reversed(ordered[-5:])
        ],
        "worst_5_scenarios_by_f1": [
            {
                "scenario": row["scenario"],
                "f1": row["f1"],
                "iou": row["iou"]
            }
            for row in ordered[:5]
        ]
    }

    summary_path = OUTPUT_DIR / "evaluation_summary.json"

    with open(summary_path, "w") as file:
        json.dump(summary, file, indent=4)

    print("\n========== FINAL RESULTS ==========")
    print("Successfully evaluated:", len(results))
    print("Failed:", len(failures))

    print("\nMACRO AVERAGES (each scenario equally weighted)")
    for metric in metric_names:
        print(
            f"{metric.upper():10s}: "
            f"mean={macro[metric]['mean']:.4f}, "
            f"median={macro[metric]['median']:.4f}, "
            f"std={macro[metric]['std']:.4f}"
        )

    print("\nMICRO-AVERAGED RESULTS (all pixels pooled)")
    print(f"Precision: {micro_precision:.4f}")
    print(f"Recall:    {micro_recall:.4f}")
    print(f"F1-score:  {micro_f1:.4f}")
    print(f"IoU:       {micro_iou:.4f}")
    print(f"Accuracy:  {micro_accuracy:.4f}")

    print("\nBest 5 scenarios by F1:")
    for row in reversed(ordered[-5:]):
        print(row["scenario"], f"F1={row['f1']:.4f}")

    print("\nWorst 5 scenarios by F1:")
    for row in ordered[:5]:
        print(row["scenario"], f"F1={row['f1']:.4f}")

    print("\nSaved metrics:", csv_path)
    print("Saved summary:", summary_path)

if failures:

    failure_path = OUTPUT_DIR / "failed_scenarios.csv"

    with open(failure_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["scenario", "error"]
        )
        writer.writeheader()
        writer.writerows(failures)

    print("Saved failure log:", failure_path)

print("\n========== EVALUATION FINISHED ==========")

