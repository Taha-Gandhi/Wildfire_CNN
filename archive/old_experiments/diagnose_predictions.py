
import numpy as np
import pandas as pd
import tifffile as tiff
import tensorflow as tf
from pathlib import Path

BASE = Path("/mnt/f/Taha/Wildfire_CNN")

MODEL_PATH = BASE / "results_linux/grouped_training/best_grouped_model.keras"
FIXED_PATH = BASE / "GeoTiff120.tif"
IGNITION_DIR = BASE / "dataset/Ignition_points"
TARGET_DIR = BASE / "dataset/Burned area"
MANIFEST_PATH = BASE / "dataset/grouped_split_manifest.csv"

# Load fixed input using original preprocessing
fixed = tiff.imread(FIXED_PATH).astype(np.float32)
fixed = fixed[:, :-1, :]
fixed[fixed == -9999] = 0

for i in range(fixed.shape[2]):
    band = fixed[:, :, i]
    mn, mx = band.min(), band.max()
    if mx > mn:
        fixed[:, :, i] = (band - mn) / (mx - mn)
    else:
        fixed[:, :, i] = 0

# Match files
ignition_files = {
    p.name.replace("__Ignition.tif", ""): p
    for p in IGNITION_DIR.glob("*.tif")
}
target_files = {
    p.name.replace("__Crown Fire Activity.tif", ""): p
    for p in TARGET_DIR.glob("*.tif")
}

manifest = pd.read_csv(MANIFEST_PATH)
scenarios = manifest.loc[
    manifest["split"] == "validation", "scenario"
].tolist()

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

all_predictions = []
all_targets = []

# Inspect all validation scenarios
for start in range(0, len(scenarios), 4):
    batch = scenarios[start:start + 4]

    xb, yb = [], []

    for name in batch:
        ignition = tiff.imread(ignition_files[name]).astype(np.float32)
        target = tiff.imread(target_files[name]).astype(np.float32)

        ignition[ignition == -9999] = 0
        target[target == -9999] = 0

        xb.append(ignition[:, :-1, None])
        yb.append(target[:, :-1, None])

    xb = np.stack(xb)
    yb = np.stack(yb)
    xf = np.repeat(fixed[None, ...], len(batch), axis=0)

    pred = model.predict([xf, xb], verbose=0)

    all_predictions.append(pred.reshape(-1))
    all_targets.append(yb.reshape(-1))

    print(f"Processed {min(start + 4, len(scenarios))}/{len(scenarios)}")

pred = np.concatenate(all_predictions)
target = np.concatenate(all_targets)

print("\n========== RAW PREDICTION DIAGNOSTICS ==========")

print("\nTARGET VALUES:")
values, counts = np.unique(target, return_counts=True)
for value, count in zip(values, counts):
    print(f"{value}: {count} pixels")

print("\nPREDICTION DISTRIBUTION:")
print("Minimum:", np.min(pred))
print("Maximum:", np.max(pred))
print("Mean:", np.mean(pred))
print("Standard deviation:", np.std(pred))

for q in [50, 90, 95, 99, 99.9, 99.99, 100]:
    print(f"Percentile {q}: {np.percentile(pred, q)}")

print("\nPREDICTED PIXELS AT DIFFERENT THRESHOLDS:")

for threshold in [
    -0.10, -0.05, -0.01, 0,
    0.001, 0.005, 0.01, 0.02,
    0.05, 0.10, 0.20, 0.50
]:
    print(
        f"Threshold {threshold:7.3f}: "
        f"{np.sum(pred >= threshold)} pixels"
    )

print("\nACTUAL FIRE PIXELS:", np.sum(target > 0))
print("TOTAL PIXELS:", target.size)
print("================================================")
