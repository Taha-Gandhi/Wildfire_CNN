"""
Select a binary classification threshold using VALIDATION scenarios only.

Run from the project root:
    python code/select_binary_threshold.py

This script does not use the test split.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
import tifffile as tiff
import tensorflow as tf


ROOT = Path(__file__).resolve().parents[1]
FIXED_INPUT_PATH = ROOT / "GeoTiff120.tif"
IGNITION_DIR = ROOT / "dataset" / "Ignition_points"
TARGET_DIR = ROOT / "dataset" / "Burned area"
MANIFEST_PATH = ROOT / "dataset" / "grouped_split_manifest.csv"

MODEL_PATH = (
    ROOT / "results_linux" / "grouped_binary_training"
    / "best_grouped_binary_model.keras"
)
OUTPUT_DIR = ROOT / "results_linux" / "grouped_binary_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Broad initial sweep. We can refine around the best threshold afterwards.
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)


def scenario_id_from_filename(filename):
    stem = Path(filename).stem
    for suffix in ("__Ignition", "__Crown Fire Activity", "__Burned area",
                   "_Ignition", "_Crown Fire Activity"):
        if stem.endswith(suffix):
            return stem[:-len(suffix)]
    match = re.match(
        r"^(.*?)(?:__|_)(?:Ignition|Crown Fire Activity|Burned area)$",
        stem, flags=re.IGNORECASE
    )
    return match.group(1) if match else stem


def index_tiffs(folder):
    paths = list(folder.glob("*.tif")) + list(folder.glob("*.tiff"))
    indexed = {}
    for path in paths:
        key = scenario_id_from_filename(path.name)
        if key in indexed:
            raise RuntimeError(f"Duplicate scenario ID: {key}")
        indexed[key] = path
    return indexed


def find_column(df, candidates, description):
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        f"Cannot identify {description} column. Columns: {list(df.columns)}"
    )


def load_fixed():
    arr = tiff.imread(FIXED_INPUT_PATH).astype(np.float32)
    if arr.ndim != 3 or arr.shape[-1] != 8:
        raise ValueError(f"Expected HxWx8 fixed raster, got {arr.shape}")
    arr[arr == -9999] = 0.0
    arr = arr[:, :-1, :]
    out = np.zeros_like(arr, dtype=np.float32)
    for band in range(arr.shape[-1]):
        layer = arr[:, :, band]
        lo, hi = float(layer.min()), float(layer.max())
        if hi > lo:
            out[:, :, band] = (layer - lo) / (hi - lo)
    return out


def load_ignition(path, shape):
    arr = tiff.imread(path).astype(np.float32)
    arr[arr == -9999] = 0.0
    arr = arr[:, :-1]
    if arr.shape != shape:
        raise ValueError(f"Shape mismatch in {path.name}: {arr.shape}")
    return arr[..., None]


def load_target(path, shape):
    arr = tiff.imread(path).astype(np.float32)
    arr[arr == -9999] = 0.0
    arr = arr[:, :-1]
    if arr.shape != shape:
        raise ValueError(f"Shape mismatch in {path.name}: {arr.shape}")
    return (arr > 0).astype(np.uint8)


def safe_div(a, b):
    return float(a / b) if b else 0.0


def main():
    print("TensorFlow:", tf.__version__)
    print("GPUs:", tf.config.list_physical_devices("GPU"))
    print("Loading best validation checkpoint:", MODEL_PATH)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    # compile=False avoids needing to deserialize the custom training loss.
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    fixed = load_fixed()
    h, w = fixed.shape[:2]
    ign_index = index_tiffs(IGNITION_DIR)
    tgt_index = index_tiffs(TARGET_DIR)

    common = sorted(set(ign_index) & set(tgt_index))
    manifest = pd.read_csv(MANIFEST_PATH)
    scenario_col = find_column(
        manifest, ["scenario_id", "scenario", "filename", "file", "id"],
        "scenario ID"
    )
    split_col = find_column(manifest, ["split", "set", "partition"], "split")
    manifest[scenario_col] = manifest[scenario_col].astype(str).map(
        lambda x: scenario_id_from_filename(Path(x).name)
    )
    manifest[split_col] = manifest[split_col].astype(str).str.lower().str.strip()
    split_map = dict(zip(manifest[scenario_col], manifest[split_col]))

    validation_ids = [
        sid for sid in common
        if split_map.get(sid, "") in ("validation", "val", "valid")
    ]
    if not validation_ids:
        raise RuntimeError("No validation scenarios found in manifest.")

    print(f"Validation scenarios: {len(validation_ids)}")
    print("Thresholds:", THRESHOLDS.tolist())

    # Per-threshold, per-scenario confusion counts.
    n_t = len(THRESHOLDS)
    n_s = len(validation_ids)
    tp = np.zeros((n_t, n_s), dtype=np.int64)
    fp = np.zeros((n_t, n_s), dtype=np.int64)
    fn = np.zeros((n_t, n_s), dtype=np.int64)
    tn = np.zeros((n_t, n_s), dtype=np.int64)
    actual_fire_pixels = np.zeros(n_s, dtype=np.int64)

    for i, sid in enumerate(validation_ids):
        ignition = load_ignition(ign_index[sid], (h, w))
        target = load_target(tgt_index[sid], (h, w))
        x_fixed = fixed[None, ...]
        x_ign = ignition[None, ...]

        probabilities = model.predict([x_fixed, x_ign], verbose=0)[0, ..., 0]
        if probabilities.shape != target.shape:
            raise ValueError(
                f"Prediction shape {probabilities.shape} != target {target.shape}"
            )

        y = target.astype(bool)
        actual_fire_pixels[i] = int(y.sum())

        for j, threshold in enumerate(THRESHOLDS):
            pred = probabilities >= threshold
            tp[j, i] = np.count_nonzero(pred & y)
            fp[j, i] = np.count_nonzero(pred & ~y)
            fn[j, i] = np.count_nonzero(~pred & y)
            tn[j, i] = np.count_nonzero(~pred & ~y)

        if (i + 1) % 10 == 0 or i + 1 == n_s:
            print(f"Processed {i + 1}/{n_s}: {sid}")

    rows = []
    fire_scene_mask = actual_fire_pixels > 0

    for j, threshold in enumerate(THRESHOLDS):
        TP, FP, FN, TN = tp[j].sum(), fp[j].sum(), fn[j].sum(), tn[j].sum()
        precision = safe_div(TP, TP + FP)
        recall = safe_div(TP, TP + FN)
        micro_f1 = safe_div(2 * precision * recall, precision + recall)
        iou = safe_div(TP, TP + FP + FN)
        accuracy = safe_div(TP + TN, TP + FP + FN + TN)

        scene_precision = np.divide(
            tp[j], tp[j] + fp[j],
            out=np.zeros(n_s, dtype=float), where=(tp[j] + fp[j]) > 0
        )
        scene_recall = np.divide(
            tp[j], tp[j] + fn[j],
            out=np.zeros(n_s, dtype=float), where=(tp[j] + fn[j]) > 0
        )
        scene_f1 = np.divide(
            2 * scene_precision * scene_recall,
            scene_precision + scene_recall,
            out=np.zeros(n_s, dtype=float),
            where=(scene_precision + scene_recall) > 0
        )

        # Macro F1 is calculated only over scenes with at least one actual
        # fire pixel; empty-ground-truth scenes are reported separately.
        macro_f1_fire_scenes = (
            float(scene_f1[fire_scene_mask].mean())
            if fire_scene_mask.any() else 0.0
        )

        rows.append({
            "threshold": float(threshold),
            "macro_f1_fire_scenes": macro_f1_fire_scenes,
            "micro_precision": precision,
            "micro_recall": recall,
            "micro_f1": micro_f1,
            "micro_iou": iou,
            "accuracy": accuracy,
            "TP": int(TP), "FP": int(FP), "FN": int(FN), "TN": int(TN),
            "fire_scenes": int(fire_scene_mask.sum()),
            "empty_fire_scenes": int((~fire_scene_mask).sum()),
        })

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_DIR / "validation_threshold_sweep.csv", index=False)

    # Primary selection criterion: macro F1 across fire-containing validation
    # scenes. If tied, choose the threshold with higher micro F1.
    results = results.sort_values(
        ["macro_f1_fire_scenes", "micro_f1"],
        ascending=[False, False]
    )
    best = results.iloc[0]
    best_threshold = float(best["threshold"])

    (OUTPUT_DIR / "selected_threshold.txt").write_text(
        f"{best_threshold:.2f}\n", encoding="utf-8"
    )

    print("\nVALIDATION THRESHOLD RESULTS")
    print("============================")
    print(pd.read_csv(OUTPUT_DIR / "validation_threshold_sweep.csv").to_string(index=False))
    print("\nSelected threshold:", best_threshold)
    print("Selection criterion: highest macro F1 over fire-containing validation scenes")
    print("Saved:", OUTPUT_DIR / "validation_threshold_sweep.csv")
    print("Saved:", OUTPUT_DIR / "selected_threshold.txt")
    print("\nThe test split has NOT been evaluated.")


if __name__ == "__main__":
    main()
