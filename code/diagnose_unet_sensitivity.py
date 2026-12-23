#!/usr/bin/env python3
"""Run threshold-sensitivity and ignition-sensitivity diagnostics on selected
U-Net validation scenarios. Does NOT retrain the model or use the test split.

Run from the Wildfire_CNN project root:
    python code/diagnose_unet_sensitivity.py
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import tifffile
import tensorflow as tf
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
RESULTS = ROOT / "results_linux" / "unet_ignition"
SELECTED_CSV = RESULTS / "visual_diagnostics" / "selected_scenarios_summary.csv"
MODEL_PATH = RESULTS / "best_unet_ignition.keras"
FIXED_TIF = ROOT / "GeoTiff120.tif"
OUT = RESULTS / "sensitivity_diagnostics"
THRESHOLDS = [0.50, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995]
SIGMAS = (8, 24)
SHIFTS = [(30, 0), (-30, 0), (0, 30), (0, -30)]


def get_sid(path):
    name = Path(path).stem
    return re.sub(r"(?i)(__crown fire activity|__ignition)$", "", name)


def find_files():
    ignitions, targets = {}, {}
    for p in list(DATASET.rglob("*.tif")) + list(DATASET.rglob("*.tiff")):
        sid = get_sid(p)
        low = p.stem.lower()
        if low.endswith("__ignition") or "ignition" in low:
            ignitions[sid] = p
        elif "crown fire activity" in low or "crown" in low:
            targets[sid] = p
    return ignitions, targets


def read_fixed():
    a = tifffile.imread(FIXED_TIF).astype(np.float32)
    if a.ndim == 2:
        a = a[..., None]
    a[a == -9999] = 0
    a = a[:, :-1, :]
    out = np.zeros_like(a, dtype=np.float32)
    for b in range(a.shape[-1]):
        lo, hi = float(a[..., b].min()), float(a[..., b].max())
        if hi > lo:
            out[..., b] = (a[..., b] - lo) / (hi - lo)
    return out


def read_raster(path):
    a = tifffile.imread(path).astype(np.float32)
    if a.ndim == 3:
        if a.shape[0] == 1:
            a = a[0]
        elif a.shape[-1] == 1:
            a = a[..., 0]
        else:
            raise ValueError(f"Expected single-band TIFF, got {a.shape}: {path}")
    a[a == -9999] = 0
    return a[:, :-1]


def ignition_channels(mask):
    mask = (mask > 0).astype(np.float32)
    distance = distance_transform_edt(mask == 0).astype(np.float32)
    proximity = [
        np.exp(-(distance ** 2) / (2 * sigma ** 2)).astype(np.float32)
        for sigma in SIGMAS
    ]
    return np.stack([mask, *proximity], axis=-1)


def build_input(fixed, ignition):
    return np.concatenate([fixed, ignition_channels(ignition)], axis=-1)[None, ...]


def score(actual, predicted):
    tp = int(np.logical_and(actual, predicted).sum())
    fp = int(np.logical_and(~actual, predicted).sum())
    fn = int(np.logical_and(actual, ~predicted).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return tp, fp, fn, precision, recall, f1, iou


def shift_mask(mask, dy, dx):
    """Translate ignition pixels without wraparound; discard pixels shifted off-grid."""
    shifted = np.zeros_like(mask, dtype=np.float32)
    h, w = mask.shape
    src_y0, src_y1 = max(0, -dy), min(h, h - dy)
    src_x0, src_x1 = max(0, -dx), min(w, w - dx)
    dst_y0, dst_y1 = max(0, dy), min(h, h + dy)
    dst_x0, dst_x1 = max(0, dx), min(w, w + dx)
    if src_y1 > src_y0 and src_x1 > src_x0:
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = mask[
            src_y0:src_y1, src_x0:src_x1
        ]
    return shifted


def main():
    for p in (SELECTED_CSV, MODEL_PATH, FIXED_TIF):
        if not p.exists():
            raise FileNotFoundError(f"Required file not found: {p}")

    selected = pd.read_csv(SELECTED_CSV)
    ign_files, target_files = find_files()
    fixed = read_fixed()
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    OUT.mkdir(parents=True, exist_ok=True)

    threshold_rows = []
    ignition_rows = []

    for _, row in selected.iterrows():
        sid = str(row["scenario_id"])
        if sid not in ign_files or sid not in target_files:
            raise FileNotFoundError(f"Could not match {sid} to both TIFF files.")

        ignition_raw = read_raster(ign_files[sid])
        target = read_raster(target_files[sid])
        if ignition_raw.shape != fixed.shape[:2] or target.shape != fixed.shape[:2]:
            raise ValueError(f"Raster dimensions do not match for {sid}.")

        actual = target > 0
        ignition = (ignition_raw > 0).astype(np.float32)

        # 1) Threshold sensitivity: one probability map, many thresholds.
        base_prob = model.predict(build_input(fixed, ignition), verbose=0)[0]
        if base_prob.ndim == 3:
            base_prob = base_prob[..., 0]

        for threshold in THRESHOLDS:
            pred = base_prob >= threshold
            tp, fp, fn, precision, recall, f1, iou = score(actual, pred)
            threshold_rows.append({
                "scenario_id": sid, "selection": row["selection"],
                "threshold": threshold, "TP": tp, "FP": fp, "FN": fn,
                "precision": precision, "recall": recall, "F1": f1, "IoU": iou,
                "predicted_fire_pixels": int(pred.sum())
            })

        # 2) Ignition sensitivity: ablate ignition, then translate it.
        variants = [("original", ignition)]
        variants.append(("ignition_removed", np.zeros_like(ignition)))
        for dy, dx in SHIFTS:
            variants.append((f"shift_dy{dy}_dx{dx}", shift_mask(ignition, dy, dx)))

        base_flat = base_prob.ravel()
        base_binary = base_prob >= 0.95
        for variant_name, variant_mask in variants:
            prob = model.predict(build_input(fixed, variant_mask), verbose=0)[0]
            if prob.ndim == 3:
                prob = prob[..., 0]
            binary = prob >= 0.95
            denom = np.linalg.norm(base_flat) * np.linalg.norm(prob.ravel())
            corr = float(np.dot(base_flat, prob.ravel()) / denom) if denom else np.nan
            union = int(np.logical_or(base_binary, binary).sum())
            mask_iou = (
                float(np.logical_and(base_binary, binary).sum() / union)
                if union else 1.0
            )
            ignition_rows.append({
                "scenario_id": sid, "selection": row["selection"],
                "variant": variant_name,
                "ignition_pixels": int((variant_mask > 0).sum()),
                "mean_absolute_probability_change": float(np.mean(np.abs(prob - base_prob))),
                "max_absolute_probability_change": float(np.max(np.abs(prob - base_prob))),
                "probability_map_cosine_similarity": corr,
                "predicted_mask_IoU_vs_original": mask_iou,
                "predicted_fire_pixels_at_0.95": int(binary.sum())
            })

        print(f"Finished {sid} ({row['selection']})")

    threshold_df = pd.DataFrame(threshold_rows)
    ignition_df = pd.DataFrame(ignition_rows)
    threshold_path = OUT / "threshold_sensitivity.csv"
    ignition_path = OUT / "ignition_sensitivity.csv"
    threshold_df.to_csv(threshold_path, index=False)
    ignition_df.to_csv(ignition_path, index=False)

    # Threshold curves for the three chosen cases.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, (sid, group) in zip(axes, threshold_df.groupby("scenario_id", sort=False)):
        ax.plot(group["threshold"], group["precision"], marker="o", label="Precision")
        ax.plot(group["threshold"], group["recall"], marker="o", label="Recall")
        ax.plot(group["threshold"], group["F1"], marker="o", label="F1")
        ax.set_title(sid)
        ax.set_xlabel("Threshold")
        ax.set_ylim(0, 1.02)
        ax.grid(True)
    axes[0].set_ylabel("Score")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "threshold_curves.png", dpi=180)
    plt.close(fig)

    print("\nSaved:")
    print(threshold_path)
    print(ignition_path)
    print(OUT / "threshold_curves.png")
    print("\nIgnition sensitivity summary (compare each variant with 'original'):")
    cols = ["scenario_id", "variant", "mean_absolute_probability_change",
            "probability_map_cosine_similarity", "predicted_mask_IoU_vs_original"]
    print(ignition_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
