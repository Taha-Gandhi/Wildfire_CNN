
import os
import glob
import numpy as np
import tifffile
import matplotlib.pyplot as plt

ROOT = r"D:\Thesis\Wildfire_CNN"

pred_path = os.path.join(
    ROOT, "results",
    "prediction_branch_10_point_10__Ignition.tif"
)

gt_path = glob.glob(
    os.path.join(ROOT, "dataset", "Burned area",
                 "*branch_10_point_10*")
)[0]

pred = tifffile.imread(pred_path).astype(np.float32)
gt = tifffile.imread(gt_path).astype(np.float32)
gt = gt[:, :-1]

# Match the training preprocessing:
# NoData/background becomes zero.
gt[gt == -9999] = 0

# Both crown-fire activity classes count as fire.
actual = gt > 0

# Provisional threshold
threshold = 0.5
predicted = pred >= threshold

# Confusion matrix
TP = np.sum(predicted & actual)
FP = np.sum(predicted & ~actual)
FN = np.sum(~predicted & actual)
TN = np.sum(~predicted & ~actual)

precision = TP / (TP + FP) if TP + FP else 0
recall = TP / (TP + FN) if TP + FN else 0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
iou = TP / (TP + FP + FN) if TP + FP + FN else 0
accuracy = (TP + TN) / (TP + FP + FN + TN)

print("\n--- CORRECTED EVALUATION ---")
print("Total pixels:", gt.size)
print("Actual fire pixels:", np.sum(actual))
print("Predicted fire pixels:", np.sum(predicted))
print("TP:", TP, "FP:", FP, "FN:", FN, "TN:", TN)
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-score:", round(f1, 4))
print("IoU:", round(iou, 4))
print("Accuracy:", round(accuracy, 4))

# Visualisation
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].imshow(actual, cmap="hot", vmin=0, vmax=1)
axes[0].set_title("FARSITE Ground Truth")

im = axes[1].imshow(pred, cmap="viridis")
axes[1].set_title("CNN Raw Prediction")
plt.colorbar(im, ax=axes[1])

axes[2].imshow(predicted, cmap="hot", vmin=0, vmax=1)
axes[2].set_title("CNN Prediction (Threshold 0.5)")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

out = os.path.join(ROOT, "results", "corrected_comparison.png")
plt.savefig(out, dpi=200, bbox_inches="tight")
plt.show()

print("Image saved:", out)
