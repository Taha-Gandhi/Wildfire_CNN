
from pathlib import Path
import re
import json
import numpy as np
import pandas as pd
import tifffile as tiff
import tensorflow as tf

# ============================================================
# PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FIXED_PATH = ROOT / "GeoTiff120.tif"
IGN_DIR = ROOT / "dataset" / "Ignition_points"
TARGET_DIR = ROOT / "dataset" / "Burned area"
MANIFEST_PATH = ROOT / "dataset" / "grouped_split_manifest.csv"

MODEL_PATH = (
    ROOT / "results_linux" / "unet_ignition"
    / "best_unet_ignition.keras"
)

OUT_DIR = ROOT / "results_linux" / "unet_ignition" / "test_evaluation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.95
SIGMAS = (8.0, 24.0)

# ============================================================
# FILE MATCHING
# ============================================================

def get_sid(filename):
    stem = Path(filename).stem
    for suffix in (
        "__Ignition", "__Crown Fire Activity",
        "__Burned area", "_Ignition",
        "_Crown Fire Activity"
    ):
        if stem.endswith(suffix):
            return stem[:-len(suffix)]

    return stem


def index_tiffs(folder):
    result = {}

    for p in list(folder.glob("*.tif")) + list(folder.glob("*.tiff")):
        sid = get_sid(p.name)

        if sid in result:
            raise RuntimeError(f"Duplicate scenario ID: {sid}")

        result[sid] = p

    return result


def find_col(df, candidates, description):
    for col in candidates:
        if col in df.columns:
            return col

    raise ValueError(
        f"Cannot identify {description}. Columns: {list(df.columns)}"
    )


# ============================================================
# PREPROCESSING — SAME AS U-NET TRAINING
# ============================================================

def load_fixed():
    x = tiff.imread(FIXED_PATH).astype(np.float32)

    if x.ndim != 3 or x.shape[-1] != 8:
        raise ValueError(f"Expected HxWx8 environmental raster, got {x.shape}")

    x[x == -9999] = 0.0
    x = x[:, :-1, :]

    out = np.zeros_like(x, dtype=np.float32)

    for k in range(x.shape[-1]):
        band = x[:, :, k]
        lo, hi = float(band.min()), float(band.max())

        if hi > lo:
            out[:, :, k] = (band - lo) / (hi - lo)

    return out


def load_ignition(path, shape):
    a = tiff.imread(path).astype(np.float32)
    a[a == -9999] = 0.0
    a = a[:, :-1]

    if a.shape != shape:
        raise ValueError(f"Ignition shape mismatch: {path.name}, {a.shape}")

    return (a != 0).astype(np.float32)


def make_ignition_channels(mask):
    coords = np.argwhere(mask > 0)

    if len(coords) == 0:
        raise ValueError("Ignition mask has no ignition pixels.")

    yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
    min_d2 = np.full(mask.shape, np.inf, dtype=np.float32)

    for y0, x0 in coords:
        min_d2 = np.minimum(
            min_d2, (yy - y0) ** 2 + (xx - x0) ** 2
        )

    channels = [mask]

    for sigma in SIGMAS:
        channels.append(
            np.exp(-min_d2 / (2.0 * sigma * sigma)).astype(np.float32)
        )

    return np.stack(channels, axis=-1)


def load_target(path, shape):
    a = tiff.imread(path).astype(np.float32)
    a[a == -9999] = 0.0
    a = a[:, :-1]

    if a.shape != shape:
        raise ValueError(f"Target shape mismatch: {path.name}, {a.shape}")

    return (a > 0)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(tp, fp, fn, tn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn
    }


def counts_for_scene(probability, target):
    predicted = probability >= THRESHOLD

    tp = int(np.logical_and(predicted, target).sum())
    fp = int(np.logical_and(predicted, ~target).sum())
    fn = int(np.logical_and(~predicted, target).sum())
    tn = int(np.logical_and(~predicted, ~target).sum())

    return tp, fp, fn, tn


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():
    print("TensorFlow:", tf.__version__)
    print("GPUs:", tf.config.list_physical_devices("GPU"))

    print("\nLoading environmental raster...")
    fixed = load_fixed()
    shape = fixed.shape[:2]
    print("Environmental shape:", fixed.shape)

    ign_files = index_tiffs(IGN_DIR)
    target_files = index_tiffs(TARGET_DIR)

    if set(ign_files) != set(target_files):
        raise RuntimeError("Ignition and target scenario IDs do not match.")

    manifest = pd.read_csv(MANIFEST_PATH)

    sid_col = find_col(
        manifest,
        ["scenario_id", "scenario", "filename", "file", "id"],
        "scenario ID"
    )
    split_col = find_col(
        manifest, ["split", "set", "partition"], "split"
    )
    branch_col = find_col(
        manifest, ["branch"], "branch/circuit"
    )

    manifest[sid_col] = manifest[sid_col].astype(str).map(
        lambda s: get_sid(Path(s).name)
    )
    manifest[split_col] = (
        manifest[split_col].astype(str).str.lower().str.strip()
    )

    # Verify no branch/circuit appears in multiple splits.
    branch_overlap = manifest.groupby(branch_col)[split_col].nunique()

    if (branch_overlap > 1).any():
        raise RuntimeError("Branch leakage detected in split manifest!")

    test_rows = manifest[manifest[split_col] == "test"].copy()

    test_ids = test_rows[sid_col].tolist()
    branch_map = dict(zip(test_rows[sid_col], test_rows[branch_col]))

    if len(test_ids) != len(set(test_ids)):
        raise RuntimeError("Duplicate scenario IDs in test manifest.")

    missing = set(test_ids) - set(ign_files)

    if missing:
        raise RuntimeError(f"Missing test scenario TIFFs: {list(missing)[:5]}")

    print("\nTest scenarios:", len(test_ids))
    print("Test branches/circuits:", test_rows[branch_col].nunique())
    print("Selected validation threshold:", THRESHOLD)

    print("\nLoading best U-Net checkpoint...")
    model = tf.keras.models.load_model(
        MODEL_PATH, compile=False
    )
    print("Model loaded.")

    # Check input and output dimensions.
    expected_input = tuple(model.inputs[0].shape[1:])

    print("Model input shape:", expected_input)
    print("Data input shape:", (*shape, 11))

    if expected_input != (*shape, 11):
        raise ValueError(
            f"Model expects {expected_input}, but data provides "
            f"{(*shape, 11)}."
        )

    scenario_rows = []
    total_counts = np.zeros(4, dtype=np.int64)
    fire_scene_metrics = []

    print("\nEvaluating held-out test scenarios...")

    for i, sid in enumerate(test_ids, 1):
        ignition = load_ignition(ign_files[sid], shape)
        ignition_features = make_ignition_channels(ignition)

        x = np.concatenate(
            [fixed, ignition_features], axis=-1
        )[None, ...]

        target = load_target(target_files[sid], shape)

        probability = model.predict(x, verbose=0)[0]

        if probability.ndim == 3:
            probability = probability[..., 0]

        if probability.shape != shape:
            raise ValueError(
                f"Prediction shape mismatch for {sid}: {probability.shape}"
            )

        counts = counts_for_scene(probability, target)
        total_counts += np.array(counts)

        metrics = calculate_metrics(*counts)

        if target.any():
            fire_scene_metrics.append(metrics)

        scenario_rows.append({
            "scenario": sid,
            "branch": branch_map[sid],
            "actual_fire_pixels": int(target.sum()),
            "predicted_fire_pixels": int(
                (probability >= THRESHOLD).sum()
            ),
            **metrics
        })

        if i % 25 == 0 or i == len(test_ids):
            print(f"Processed {i}/{len(test_ids)}")

    # Overall micro metrics.
    micro = calculate_metrics(*total_counts.tolist())

    # Macro metrics across all scenarios.
    macro_all = {
        key: float(np.mean([r[key] for r in scenario_rows]))
        for key in ("precision", "recall", "f1", "iou")
    }

    # Macro metrics across fire-containing scenarios only.
    macro_fire = {
        key: float(np.mean([r[key] for r in fire_scene_metrics]))
        for key in ("precision", "recall", "f1", "iou")
    }

    # Save per-scenario results.
    scenario_df = pd.DataFrame(scenario_rows)
    scenario_df.to_csv(
        OUT_DIR / "test_per_scenario.csv", index=False
    )

    summary = {
        "model": "Original ignition-aware U-Net",
        "checkpoint": str(MODEL_PATH),
        "test_scenarios": len(test_ids),
        "test_branches": int(test_rows[branch_col].nunique()),
        "threshold": THRESHOLD,
        "micro": micro,
        "macro_all_scenarios": macro_all,
        "macro_fire_scenarios_only": macro_fire
    }

    with open(OUT_DIR / "test_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n========== FINAL U-NET TEST RESULTS ==========")
    print("Threshold:", THRESHOLD)

    for key in ("precision", "recall", "f1", "iou"):
        print(f"Micro {key}: {micro[key]:.5f}")
        print(f"Macro all scenarios {key}: {macro_all[key]:.5f}")
        print(f"Macro fire scenarios {key}: {macro_fire[key]:.5f}")

    print("\nConfusion matrix:")
    print("TP:", micro["tp"])
    print("FP:", micro["fp"])
    print("FN:", micro["fn"])
    print("TN:", micro["tn"])

    print("\nResults saved to:", OUT_DIR.resolve())


if __name__ == "__main__":
    main()
