
import os
import numpy as np
import pandas as pd
import tifffile as tiff
import tensorflow as tf

from pathlib import Path
from sklearn.metrics import confusion_matrix

# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path("/mnt/f/Taha/Wildfire_CNN")

FIXED_INPUT_PATH = BASE_DIR / "GeoTiff120.tif"
IGNITION_DIR = BASE_DIR / "dataset" / "Ignition_points"
TARGET_DIR = BASE_DIR / "dataset" / "Burned area"
MANIFEST_PATH = BASE_DIR / "dataset" / "grouped_split_manifest.csv"

MODEL_PATH = (
    BASE_DIR / "results_linux" / "grouped_training"
    / "best_grouped_model.keras"
)

OUTPUT_DIR = BASE_DIR / "results_linux" / "grouped_test_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 8

# ============================================================
# 2. GPU
# ============================================================

gpus = tf.config.list_physical_devices("GPU")
print("GPUs:", gpus)

for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# ============================================================
# 3. LOAD FIXED ENVIRONMENTAL INPUT
# ============================================================

print("\nLoading environmental layers...")

fixed = tiff.imread(FIXED_INPUT_PATH).astype(np.float32)
fixed = fixed[:, :-1, :]
fixed[fixed == -9999] = 0

for i in range(fixed.shape[2]):
    band = fixed[:, :, i]
    min_val = np.min(band)
    max_val = np.max(band)

    if max_val != min_val:
        fixed[:, :, i] = (
            (band - min_val) / (max_val - min_val)
        )
    else:
        fixed[:, :, i] = 0

print("Fixed input:", fixed.shape)

# ============================================================
# 4. MATCH SCENARIO FILES
# ============================================================

ignition_files = {
    p.name.replace("__Ignition.tif", ""): p
    for p in IGNITION_DIR.glob("*.tif")
}

target_files = {
    p.name.replace("__Crown Fire Activity.tif", ""): p
    for p in TARGET_DIR.glob("*.tif")
}

if set(ignition_files) != set(target_files):
    raise ValueError("Ignition and target files do not match.")

# ============================================================
# 5. LOAD SPLIT MANIFEST
# ============================================================

manifest = pd.read_csv(MANIFEST_PATH)

branch_overlap = manifest.groupby("branch")["split"].nunique()

if (branch_overlap > 1).any():
    raise ValueError("Branch leakage detected!")

validation_scenarios = manifest.loc[
    manifest["split"] == "validation", "scenario"
].tolist()

test_scenarios = manifest.loc[
    manifest["split"] == "test", "scenario"
].tolist()

print("Validation scenarios:", len(validation_scenarios))
print("Test scenarios:", len(test_scenarios))

# ============================================================
# 6. LOAD TRAINED MODEL
# ============================================================

print("\nLoading best grouped model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded successfully.")

# ============================================================
# 7. METRIC FUNCTIONS
# ============================================================

def calculate_metrics(tp, fp, fn, tn):

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    iou = tp / (tp + fp + fn) if tp + fp + fn else 0

    accuracy = (
        (tp + tn) / (tp + fp + fn + tn)
        if tp + fp + fn + tn else 0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "accuracy": accuracy
    }


# ============================================================
# 8. RUN INFERENCE AND COLLECT CONFUSION COUNTS
# ============================================================

def evaluate_scenarios(scenarios, thresholds, split_name):

    print(f"\nEvaluating {split_name}: {len(scenarios)} scenarios")

    results = []

    for start in range(0, len(scenarios), BATCH_SIZE):

        batch = scenarios[start:start + BATCH_SIZE]

        ignition_batch = []
        target_batch = []

        for scenario in batch:

            ignition = tiff.imread(
                ignition_files[scenario]
            ).astype(np.float32)

            target = tiff.imread(
                target_files[scenario]
            ).astype(np.float32)

            ignition[ignition == -9999] = 0
            target[target == -9999] = 0

            ignition_batch.append(
                ignition[:, :-1, np.newaxis]
            )

            target_batch.append(
                target[:, :-1, np.newaxis]
            )

        X_sparse = np.stack(ignition_batch)
        Y = np.stack(target_batch)

        X_fixed = np.repeat(
            fixed[np.newaxis, ...],
            len(batch),
            axis=0
        )

        predictions = model.predict(
            [X_fixed, X_sparse],
            verbose=0
        )

        for i, scenario in enumerate(batch):

            actual = Y[i, :, :, 0] > 0
            raw_prediction = predictions[i, :, :, 0]

            results.append({
                "scenario": scenario,
                "branch": scenario.split("_point_")[0],
                "actual": actual,
                "prediction": raw_prediction
            })

        completed = min(start + len(batch), len(scenarios))
        print(f"Processed {completed}/{len(scenarios)}")

    # Calculate metrics at each threshold
    threshold_results = []

    for threshold in thresholds:

        total_tp = total_fp = total_fn = total_tn = 0
        scenario_f1 = []

        for item in results:

            actual = item["actual"]
            predicted = item["prediction"] >= threshold

            tp = int(np.sum(actual & predicted))
            fp = int(np.sum(~actual & predicted))
            fn = int(np.sum(actual & ~predicted))
            tn = int(np.sum(~actual & ~predicted))

            total_tp += tp
            total_fp += fp
            total_fn += fn
            total_tn += tn

            metrics = calculate_metrics(tp, fp, fn, tn)

            # Exclude empty ground-truth fire scenes from macro F1.
            # They remain included in the overall confusion counts.
            if np.any(actual):
                scenario_f1.append(metrics["f1"])

        overall = calculate_metrics(
            total_tp, total_fp, total_fn, total_tn
        )

        threshold_results.append({
            "threshold": threshold,
            "macro_f1_fire_scenes": (
                np.mean(scenario_f1) if scenario_f1 else 0
            ),
            "micro_precision": overall["precision"],
            "micro_recall": overall["recall"],
            "micro_f1": overall["f1"],
            "micro_iou": overall["iou"],
            "accuracy": overall["accuracy"],
            "TP": total_tp,
            "FP": total_fp,
            "FN": total_fn,
            "TN": total_tn,
            "empty_fire_scenes": sum(
                not np.any(x["actual"]) for x in results
            )
        })

    return results, pd.DataFrame(threshold_results)


# ============================================================
# 9. VALIDATION: SELECT THRESHOLD
# ============================================================

thresholds = np.round(np.arange(0.10, 1.00, 0.05), 2)

validation_results, validation_sweep = evaluate_scenarios(
    validation_scenarios,
    thresholds,
    "VALIDATION"
)

validation_sweep.to_csv(
    OUTPUT_DIR / "validation_threshold_sweep.csv",
    index=False
)

# Select threshold with highest macro F1 on fire-containing scenes
best_index = validation_sweep[
    "macro_f1_fire_scenes"
].idxmax()

best_threshold = float(
    validation_sweep.loc[best_index, "threshold"]
)

print("\nVALIDATION THRESHOLD RESULTS")
print(validation_sweep.to_string(index=False))

print("\nSelected threshold:", best_threshold)

with open(OUTPUT_DIR / "selected_threshold.txt", "w") as f:
    f.write(str(best_threshold))

# ============================================================
# 10. FINAL TEST: USE SELECTED THRESHOLD ONLY
# ============================================================

test_results, test_sweep = evaluate_scenarios(
    test_scenarios,
    [best_threshold],
    "FINAL TEST"
)

test_metrics = test_sweep.iloc[0].to_dict()

# ============================================================
# 11. PER-SCENARIO TEST METRICS
# ============================================================

scenario_rows = []

for item in test_results:

    actual = item["actual"]
    predicted = item["prediction"] >= best_threshold

    tp = int(np.sum(actual & predicted))
    fp = int(np.sum(~actual & predicted))
    fn = int(np.sum(actual & ~predicted))
    tn = int(np.sum(~actual & ~predicted))

    metrics = calculate_metrics(tp, fp, fn, tn)

    scenario_rows.append({
        "scenario": item["scenario"],
        "branch": item["branch"],
        "actual_fire_pixels": int(np.sum(actual)),
        "predicted_fire_pixels": int(np.sum(predicted)),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        **metrics
    })

scenario_df = pd.DataFrame(scenario_rows)

scenario_df.to_csv(
    OUTPUT_DIR / "test_scenario_metrics.csv",
    index=False
)

# ============================================================
# 12. PER-BRANCH TEST METRICS
# ============================================================

branch_rows = []

for branch, group in scenario_df.groupby("branch"):

    tp = int(group["TP"].sum())
    fp = int(group["FP"].sum())
    fn = int(group["FN"].sum())
    tn = int(group["TN"].sum())

    metrics = calculate_metrics(tp, fp, fn, tn)

    branch_rows.append({
        "branch": branch,
        "scenarios": len(group),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        **metrics
    })

branch_df = pd.DataFrame(branch_rows)

branch_df.to_csv(
    OUTPUT_DIR / "test_branch_metrics.csv",
    index=False
)

# ============================================================
# 13. SAVE FINAL SUMMARY
# ============================================================

with open(OUTPUT_DIR / "test_summary.txt", "w") as f:

    f.write("GROUPED CNN FINAL TEST RESULTS\n")
    f.write("==============================\n\n")
    f.write(f"Test scenarios: {len(test_scenarios)}\n")
    f.write(f"Test branches: {len(branch_df)}\n")
    f.write(f"Selected validation threshold: {best_threshold}\n\n")

    for key, value in test_metrics.items():
        f.write(f"{key}: {value}\n")

print("\nFINAL TEST RESULTS")
print("==================")
for key, value in test_metrics.items():
    print(f"{key}: {value}")

print("\nPER-BRANCH RESULTS")
print(branch_df.to_string(index=False))

print("\nAll results saved to:")
print(OUTPUT_DIR)
