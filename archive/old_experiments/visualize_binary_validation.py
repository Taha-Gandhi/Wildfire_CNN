"""
Visual diagnostic of three validation scenarios for the binary wildfire CNN.

Run from the project root:
    python code/visualize_binary_validation.py

The script selects:
  - best-F1 fire-containing validation scenario
  - median-F1 fire-containing validation scenario
  - worst-F1 fire-containing validation scenario

It uses the validation-selected threshold and NEVER evaluates the test split.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
import tifffile as tiff
import tensorflow as tf
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
FIXED_INPUT_PATH = ROOT / "GeoTiff120.tif"
IGNITION_DIR = ROOT / "dataset" / "Ignition_points"
TARGET_DIR = ROOT / "dataset" / "Burned area"
MANIFEST_PATH = ROOT / "dataset" / "grouped_split_manifest.csv"

MODEL_PATH = (
    ROOT / "results_linux" / "grouped_binary_training"
    / "best_grouped_binary_model.keras"
)
THRESHOLD_PATH = (
    ROOT / "results_linux" / "grouped_binary_validation"
    / "selected_threshold.txt"
)
OUTPUT_DIR = ROOT / "results_linux" / "grouped_binary_validation" / "visual_diagnostics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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
        raise ValueError(f"Ignition shape mismatch in {path.name}: {arr.shape}")
    return arr[..., None]


def load_target(path, shape):
    arr = tiff.imread(path).astype(np.float32)
    arr[arr == -9999] = 0.0
    arr = arr[:, :-1]
    if arr.shape != shape:
        raise ValueError(f"Target shape mismatch in {path.name}: {arr.shape}")
    return arr > 0


def safe_div(a, b):
    return float(a / b) if b else 0.0


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)
    if not THRESHOLD_PATH.exists():
        raise FileNotFoundError(THRESHOLD_PATH)

    threshold = float(THRESHOLD_PATH.read_text().strip())
    print("Using validation-selected threshold:", threshold)
    print("Loading model:", MODEL_PATH)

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

    records = []
    print(f"Analysing {len(validation_ids)} validation scenarios...")
    for i, sid in enumerate(validation_ids, start=1):
        ignition = load_ignition(ign_index[sid], (h, w))
        actual = load_target(tgt_index[sid], (h, w))
        probability = model.predict(
            [fixed[None, ...], ignition[None, ...]], verbose=0
        )[0, ..., 0]
        predicted = probability >= threshold

        tp = int(np.count_nonzero(predicted & actual))
        fp = int(np.count_nonzero(predicted & ~actual))
        fn = int(np.count_nonzero(~predicted & actual))
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)

        records.append({
            "scenario": sid,
            "f1": f1,
            "precision": precision,
            "recall": recall,
            "actual_fire_pixels": int(actual.sum()),
            "predicted_fire_pixels": int(predicted.sum()),
            "TP": tp, "FP": fp, "FN": fn,
            "actual": actual,
            "predicted": predicted,
            "probability": probability,
            "ignition": ignition[..., 0],
        })

        if i % 10 == 0 or i == len(validation_ids):
            print(f"Processed {i}/{len(validation_ids)}")

    # Exclude scenarios without actual fire from best/median/worst selection.
    fire_records = [r for r in records if r["actual_fire_pixels"] > 0]
    if not fire_records:
        raise RuntimeError("No validation scenarios contain actual fire.")

    ranked = sorted(fire_records, key=lambda r: r["f1"])
    selected = [
        ("worst", ranked[0]),
        ("median", ranked[len(ranked) // 2]),
        ("best", ranked[-1]),
    ]

    summary_rows = []
    for label, r in selected:
        summary_rows.append({
            "selection": label,
            "scenario": r["scenario"],
            "F1": r["f1"],
            "precision": r["precision"],
            "recall": r["recall"],
            "actual_fire_pixels": r["actual_fire_pixels"],
            "predicted_fire_pixels": r["predicted_fire_pixels"],
            "TP": r["TP"], "FP": r["FP"], "FN": r["FN"],
        })

        actual = r["actual"]
        predicted = r["predicted"]
        probability = r["probability"]
        ignition = r["ignition"]

        # Error overlay: TP=green, FP=red, FN=blue, TN=black.
        overlay = np.zeros((*actual.shape, 3), dtype=np.float32)
        overlay[predicted & actual] = (0.0, 0.8, 0.0)   # TP
        overlay[predicted & ~actual] = (1.0, 0.0, 0.0)  # FP
        overlay[~predicted & actual] = (0.0, 0.35, 1.0) # FN

        fig, axes = plt.subplots(1, 4, figsize=(19, 5))
        axes[0].imshow(actual, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title("Actual FARSITE fire")
        axes[1].imshow(probability, cmap="inferno", vmin=0, vmax=1)
        axes[1].set_title("CNN fire score")
        axes[2].imshow(predicted, cmap="gray", vmin=0, vmax=1)
        axes[2].set_title(f"CNN binary prediction (threshold={threshold:.2f})")
        axes[3].imshow(overlay)
        axes[3].set_title("Errors: TP green | FP red | FN blue")

        for ax in axes:
            ax.axis("off")

        fig.suptitle(
            f"{label.upper()} validation case: {r['scenario']} | "
            f"F1={r['f1']:.4f}, P={r['precision']:.4f}, "
            f"R={r['recall']:.4f}",
            fontsize=12
        )
        fig.tight_layout()
        output_path = OUTPUT_DIR / f"{label}_{r['scenario']}.png"
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print("Saved:", output_path)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT_DIR / "selected_scenarios_summary.csv", index=False)

    print("\nSELECTED VALIDATION SCENARIOS")
    print("=============================")
    print(summary.to_string(index=False))
    print("\nOutput folder:", OUTPUT_DIR)
    print("Only validation scenarios were used. Test split remains untouched.")


if __name__ == "__main__":
    main()
