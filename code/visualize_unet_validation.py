#!/usr/bin/env python3
"""Plot best, median and worst fire-containing validation cases for the U-Net.

Run from the Wildfire_CNN project root:
    python code/visualize_unet_validation.py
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
METRICS_CSV = RESULTS / "validation_scenario_metrics.csv"
MODEL_PATH = RESULTS / "best_unet_ignition.keras"
FIXED_TIF = ROOT / "GeoTiff120.tif"
OUTPUT_DIR = RESULTS / "visual_diagnostics"
THRESHOLD = 0.95
SIGMAS = (8, 24)

def get_sid(path):
    name = Path(path).stem
    return re.sub(
        r"(?i)(__crown fire activity|__ignition)$",
        "",
        name
    )


def find_scenario_files():
    ignition, targets = {}, {}
    for p in list(DATASET.rglob("*.tif")) + list(DATASET.rglob("*.tiff")):
        low = p.stem.lower()
        sid = get_sid(p)
        if "ignition" in low:
            ignition[sid] = p
        elif any(k in low for k in ("crown", "target", "fire_activity")):
            targets[sid] = p
    return ignition, targets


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


def read_single_band(path):
    a = tifffile.imread(path).astype(np.float32)
    if a.ndim == 3:
        if a.shape[0] == 1:
            a = a[0]
        elif a.shape[-1] == 1:
            a = a[..., 0]
        else:
            raise ValueError(f"Expected single-band raster, got {a.shape}: {path}")
    a[a == -9999] = 0
    return a[:, :-1]


def make_features(fixed, ignition_path, target_path):
    ignition = read_single_band(ignition_path)
    target = read_single_band(target_path)
    if ignition.shape != fixed.shape[:2] or target.shape != fixed.shape[:2]:
        raise ValueError(
            f"Raster shape mismatch for {ignition_path.name}: "
            f"fixed={fixed.shape[:2]}, ignition={ignition.shape}, target={target.shape}"
        )
    mask = (ignition > 0).astype(np.float32)
    distance = distance_transform_edt(mask == 0).astype(np.float32)
    proximity = [
        np.exp(-(distance ** 2) / (2 * sigma ** 2)).astype(np.float32)
        for sigma in SIGMAS
    ]
    x = np.concatenate([fixed, mask[..., None],
                        proximity[0][..., None], proximity[1][..., None]], axis=-1)
    return x[None, ...], (target > 0).astype(bool), mask


def save_plot(sid, f1, prob, actual, ignition, destination):
    pred = prob >= THRESHOLD
    tp = actual & pred
    fp = (~actual) & pred
    fn = actual & (~pred)
    error = tp.astype(np.uint8) + 2 * fp.astype(np.uint8) + 3 * fn.astype(np.uint8)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    panels = [
        (actual, "Actual fire"),
        (pred, f"Predicted fire (threshold {THRESHOLD})"),
        (ignition > 0, "Ignition pixels"),
        (prob, "Predicted fire score"),
        (error, "Error map (1=TP, 2=FP, 3=FN)"),
    ]
    for ax, (data, title) in zip(axes.flat, panels):
        if title == "Predicted fire score":
            ax.imshow(data, vmin=0, vmax=1)
        else:
            ax.imshow(data)
        ax.set_title(title)
        ax.axis("off")

    axes.flat[5].axis("off")
    axes.flat[5].text(
        0.02, 0.96,
        f"Scenario: {sid}\nValidation F1: {f1:.4f}\n"
        f"Actual fire pixels: {int(actual.sum()):,}\n"
        f"Predicted fire pixels: {int(pred.sum()):,}\n"
        f"TP: {int(tp.sum()):,}   FP: {int(fp.sum()):,}\n"
        f"FN: {int(fn.sum()):,}",
        va="top", fontsize=12
    )
    fig.suptitle(f"U-Net validation diagnostic — {sid}")
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    for p in (METRICS_CSV, MODEL_PATH, FIXED_TIF):
        if not p.exists():
            raise FileNotFoundError(f"Required file not found: {p}")

    metrics = pd.read_csv(METRICS_CSV)
    required = {"scenario_id", "f1", "actual_fire_pixels"}
    if not required.issubset(metrics.columns):
        raise ValueError(f"Expected columns {sorted(required)}; found {list(metrics.columns)}")

    metrics = (metrics[metrics.actual_fire_pixels > 0]
               .dropna(subset=["f1"]).sort_values("f1").reset_index(drop=True))
    if metrics.empty:
        raise RuntimeError("No fire-containing validation scenarios in the metrics CSV.")

    n = len(metrics)
    chosen = {
        "worst": metrics.iloc[0],
        "median": metrics.iloc[n // 2],
        "best": metrics.iloc[-1],
    }
    ignition_files, target_files = find_scenario_files()
    fixed = read_fixed()
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for label, row in chosen.items():
        sid = str(row.scenario_id)
        if sid not in ignition_files or sid not in target_files:
            raise FileNotFoundError(
                f"Could not match {sid} to ignition and target TIFFs. "
                "Check the filename matching function get_sid()."
            )
        x, actual, ignition = make_features(fixed, ignition_files[sid], target_files[sid])
        prob = model.predict(x, verbose=0)[0]
        if prob.ndim == 3:
            prob = prob[..., 0]
        pred = prob >= THRESHOLD
        tp = int((actual & pred).sum())
        fp = int(((~actual) & pred).sum())
        fn = int((actual & (~pred)).sum())
        png = OUTPUT_DIR / f"{label}_{sid}.png"
        save_plot(sid, float(row.f1), prob, actual, ignition, png)
        rows.append({
            "selection": label, "scenario_id": sid,
            "validation_f1": float(row.f1), "threshold": THRESHOLD,
            "actual_fire_pixels": int(actual.sum()),
            "predicted_fire_pixels": int(pred.sum()),
            "TP": tp, "FP": fp, "FN": fn, "image": str(png)
        })
        print(f"{label.upper()}: {sid} | F1={float(row.f1):.4f} | {png}")

    summary_path = OUTPUT_DIR / "selected_scenarios_summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    print(f"\nFinished. Output folder: {OUTPUT_DIR}")
    print(f"Summary CSV: {summary_path}")


if __name__ == "__main__":
    main()
