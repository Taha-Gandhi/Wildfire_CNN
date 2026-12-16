"""
Diagnose whether the binary CNN responds to different ignition inputs.

Run from project root:
    python code/check_ignition_sensitivity.py

This checks validation scenarios only and does not touch the test split.
It reports ignition raster statistics and pairwise differences between
the CNN's continuous prediction maps.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
import tifffile as tiff
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
FIXED_PATH = ROOT / "GeoTiff120.tif"
IGNITION_DIR = ROOT / "dataset" / "Ignition_points"
TARGET_DIR = ROOT / "dataset" / "Burned area"
MANIFEST_PATH = ROOT / "dataset" / "grouped_split_manifest.csv"
MODEL_PATH = (
    ROOT / "results_linux" / "grouped_binary_training"
    / "best_grouped_binary_model.keras"
)
OUT_DIR = ROOT / "results_linux" / "grouped_binary_validation" / "ignition_sensitivity"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# These are the three cases shown in the diagnostic images.
REQUESTED_IDS = [
    "branch_26_point_13",
    "branch_38_point_28",
    "branch_26_point_25",
]


def scenario_id(filename):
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
    result = {}
    for p in list(folder.glob("*.tif")) + list(folder.glob("*.tiff")):
        key = scenario_id(p.name)
        if key in result:
            raise RuntimeError(f"Duplicate ID {key} in {folder}")
        result[key] = p
    return result


def find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Missing expected manifest column. Found {list(df.columns)}")


def load_fixed():
    x = tiff.imread(FIXED_PATH).astype(np.float32)
    x[x == -9999] = 0
    x = x[:, :-1, :]
    out = np.zeros_like(x, dtype=np.float32)
    for k in range(x.shape[-1]):
        lo, hi = float(x[:, :, k].min()), float(x[:, :, k].max())
        if hi > lo:
            out[:, :, k] = (x[:, :, k] - lo) / (hi - lo)
    return out


def load_ignition(path, shape):
    a = tiff.imread(path).astype(np.float32)
    raw_shape = a.shape
    raw_min, raw_max = float(np.nanmin(a)), float(np.nanmax(a))
    raw_nodata = int(np.count_nonzero(a == -9999))
    raw_nonzero = int(np.count_nonzero((a != 0) & (a != -9999)))
    a[a == -9999] = 0
    a = a[:, :-1]
    if a.shape != shape:
        raise ValueError(f"{path.name}: got {a.shape}, expected {shape}")
    return a[..., None], {
        "scenario": scenario_id(path.name),
        "file": path.name,
        "original_shape": str(raw_shape),
        "raw_min": raw_min,
        "raw_max": raw_max,
        "raw_nonzero_non_nodata": raw_nonzero,
        "raw_nodata_pixels": raw_nodata,
        "processed_nonzero": int(np.count_nonzero(a)),
        "processed_unique_values": int(np.unique(a).size),
        "processed_min": float(a.min()),
        "processed_max": float(a.max()),
    }


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    fixed = load_fixed()
    h, w = fixed.shape[:2]

    ign_index = index_tiffs(IGNITION_DIR)
    tgt_index = index_tiffs(TARGET_DIR)
    manifest = pd.read_csv(MANIFEST_PATH)
    sid_col = find_col(manifest, ["scenario_id", "scenario", "filename", "file", "id"])
    split_col = find_col(manifest, ["split", "set", "partition"])
    manifest[sid_col] = manifest[sid_col].astype(str).map(
        lambda s: scenario_id(Path(s).name)
    )
    manifest[split_col] = manifest[split_col].astype(str).str.lower().str.strip()
    split = dict(zip(manifest[sid_col], manifest[split_col]))

    validation_ids = sorted(
        sid for sid in ign_index
        if sid in tgt_index and split.get(sid, "") in ("validation", "val", "valid")
    )
    selected = [sid for sid in REQUESTED_IDS if sid in validation_ids]
    if len(selected) != len(REQUESTED_IDS):
        raise RuntimeError(
            f"Could not find all requested validation IDs. Found: {selected}"
        )

    rows = []
    predictions = {}
    ignition_arrays = {}

    for sid in selected:
        ignition, stats = load_ignition(ign_index[sid], (h, w))
        pred = model.predict([fixed[None, ...], ignition[None, ...]], verbose=0)[0, ..., 0]
        rows.append(stats | {
            "prediction_min": float(pred.min()),
            "prediction_max": float(pred.max()),
            "prediction_mean": float(pred.mean()),
            "prediction_std": float(pred.std()),
        })
        predictions[sid] = pred
        ignition_arrays[sid] = ignition[..., 0]

    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(OUT_DIR / "ignition_and_prediction_stats.csv", index=False)

    pair_rows = []
    for i in range(len(selected)):
        for j in range(i + 1, len(selected)):
            a, b = selected[i], selected[j]
            pa, pb = predictions[a], predictions[b]
            ia, ib = ignition_arrays[a], ignition_arrays[b]
            pair_rows.append({
                "scenario_A": a,
                "scenario_B": b,
                "ignition_pixels_A": int(np.count_nonzero(ia)),
                "ignition_pixels_B": int(np.count_nonzero(ib)),
                "ignition_maps_equal": bool(np.array_equal(ia, ib)),
                "prediction_maps_equal": bool(np.array_equal(pa, pb)),
                "prediction_mean_abs_difference": float(np.mean(np.abs(pa - pb))),
                "prediction_max_abs_difference": float(np.max(np.abs(pa - pb))),
                "prediction_correlation": float(np.corrcoef(pa.ravel(), pb.ravel())[0, 1]),
            })

    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(OUT_DIR / "pairwise_prediction_differences.csv", index=False)

    print("\nIGNITION INPUT AND PREDICTION STATISTICS")
    print("=======================================")
    print(stats_df.to_string(index=False))
    print("\nPAIRWISE DIFFERENCES")
    print("====================")
    print(pair_df.to_string(index=False))
    print("\nSaved files:")
    print(OUT_DIR / "ignition_and_prediction_stats.csv")
    print(OUT_DIR / "pairwise_prediction_differences.csv")
    print("\nInterpretation:")
    print("- If ignition rasters differ but prediction maps are almost identical,")
    print("  the CNN is not responding adequately to ignition inputs.")
    print("- If ignition rasters are identical/empty, investigate data pairing or preprocessing.")
    print("- If predictions differ substantially, the visual similarity may be misleading.")


if __name__ == "__main__":
    main()
