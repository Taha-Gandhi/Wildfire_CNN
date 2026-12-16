
import os
import numpy as np
import tensorflow as tf
import tifffile as tiff
import matplotlib.pyplot as plt

# --------------------------------------------------
# Configuration
# --------------------------------------------------
SCENARIO = "branch_10_point_10"
THRESHOLD = 0.5

IGNITION_DIR = "dataset/Ignition_points"
GROUND_TRUTH_DIR = "dataset/Burned area"
OUTPUT_DIR = "results_linux"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Use GPU memory growth
gpus = tf.config.list_physical_devices("GPU")
if not gpus:
    raise RuntimeError("No GPU detected!")

for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

print("GPU:", gpus[0].name)

# --------------------------------------------------
# Load model
# --------------------------------------------------
print("\nLoading model...")
model = tf.keras.models.load_model(
    "Prediction_model.h5",
    compile=False
)

# --------------------------------------------------
# Load and preprocess environmental layers
# --------------------------------------------------
print("Loading environmental layers...")

fixed = tiff.imread("GeoTiff120.tif")
fixed = fixed[:, :-1, :].astype(np.float32)

# Original preprocessing: replace NoData with zero
fixed[fixed == -9999] = 0

# Original per-band min-max normalization
normalized = np.zeros_like(fixed, dtype=np.float32)

for i in range(fixed.shape[2]):
    layer = fixed[:, :, i]
    min_val = np.min(layer)
    max_val = np.max(layer)

    if max_val != min_val:
        normalized[:, :, i] = (layer - min_val) / (max_val - min_val)

fixed_input = np.expand_dims(normalized, axis=0)

# --------------------------------------------------
# Load matching ignition and ground truth
# --------------------------------------------------
ignition_path = os.path.join(
    IGNITION_DIR, f"{SCENARIO}__Ignition.tif"
)

ground_truth_path = os.path.join(
    GROUND_TRUTH_DIR,
    f"{SCENARIO}__Crown Fire Activity.tif"
)

if not os.path.exists(ignition_path):
    raise FileNotFoundError(ignition_path)

if not os.path.exists(ground_truth_path):
    raise FileNotFoundError(ground_truth_path)

ignition = tiff.imread(ignition_path).astype(np.float32)
ground_truth = tiff.imread(ground_truth_path).astype(np.float32)

# Original preprocessing
ignition[ignition == -9999] = 0
ground_truth[ground_truth == -9999] = 0

# Remove final column to match CNN dimensions
ignition = ignition[:, :-1]
ground_truth = ground_truth[:, :-1]

ignition_input = ignition[np.newaxis, :, :, np.newaxis]

print("Environmental input:", fixed_input.shape)
print("Ignition input:", ignition_input.shape)
print("Ground truth:", ground_truth.shape)

# --------------------------------------------------
# Run prediction
# --------------------------------------------------
print("\nRunning prediction on RTX 4090...")

with tf.device("/GPU:0"):
    prediction = model.predict(
        [fixed_input, ignition_input],
        verbose=0
    )

prediction = np.squeeze(prediction)

# --------------------------------------------------
# Calculate evaluation metrics
# --------------------------------------------------
actual = ground_truth > 0
predicted = prediction >= THRESHOLD

TP = int(np.sum(actual & predicted))
FP = int(np.sum(~actual & predicted))
FN = int(np.sum(actual & ~predicted))
TN = int(np.sum(~actual & ~predicted))

precision = TP / (TP + FP) if TP + FP else 0
recall = TP / (TP + FN) if TP + FN else 0
f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)
iou = TP / (TP + FP + FN) if TP + FP + FN else 0
accuracy = (TP + TN) / (TP + TN + FP + FN)

print("\n========== EVALUATION RESULTS ==========")
print("Scenario:", SCENARIO)
print("Threshold:", THRESHOLD)
print("Actual fire pixels:", int(np.sum(actual)))
print("Predicted fire pixels:", int(np.sum(predicted)))
print("TP:", TP)
print("FP:", FP)
print("FN:", FN)
print("TN:", TN)
print("----------------------------------------")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"IoU:       {iou:.4f}")
print(f"Accuracy:  {accuracy:.4f}")
print("Raw prediction min:", float(prediction.min()))
print("Raw prediction max:", float(prediction.max()))
print("========================================")

# --------------------------------------------------
# Save prediction and comparison image
# --------------------------------------------------
prediction_path = os.path.join(
    OUTPUT_DIR, f"{SCENARIO}_prediction.tif"
)
tiff.imwrite(prediction_path, prediction.astype(np.float32))

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].imshow(actual, cmap="hot")
axes[0].set_title("FARSITE Ground Truth")

im = axes[1].imshow(prediction, cmap="viridis")
axes[1].set_title("CNN Raw Output")
fig.colorbar(im, ax=axes[1], fraction=0.046)

axes[2].imshow(predicted, cmap="hot")
axes[2].set_title(f"CNN Prediction (threshold={THRESHOLD})")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

image_path = os.path.join(
    OUTPUT_DIR, f"{SCENARIO}_comparison.png"
)
plt.savefig(image_path, dpi=200, bbox_inches="tight")
plt.close()

print("\nSaved prediction:", prediction_path)
print("Saved comparison:", image_path)
