"""Ignition ablation test. Run from project root:
python code/ignition_ablation_test.py
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import tifffile as tiff
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "results_linux/grouped_binary_training/best_grouped_binary_model.keras"
FIXED = ROOT / "GeoTiff120.tif"
IGN_DIR = ROOT / "dataset/Ignition_points"
MANIFEST = ROOT / "dataset/grouped_split_manifest.csv"
OUT = ROOT / "results_linux/grouped_binary_validation/ignition_ablation"
OUT.mkdir(parents=True, exist_ok=True)
CASES = ["branch_26_point_13", "branch_38_point_28", "branch_26_point_25"]

def sid(name):
    s = Path(name).stem
    for suf in ("__Ignition", "_Ignition"):
        if s.endswith(suf):
            return s[:-len(suf)]
    return s

def main():
    fixed = tiff.imread(FIXED).astype(np.float32)
    fixed[fixed == -9999] = 0
    fixed = fixed[:, :-1, :]
    norm = np.zeros_like(fixed)
    for k in range(fixed.shape[-1]):
        a = fixed[:, :, k]
        lo, hi = a.min(), a.max()
        if hi > lo:
            norm[:, :, k] = (a - lo) / (hi - lo)

    manifest = pd.read_csv(MANIFEST)
    sc = next(c for c in ["scenario_id", "scenario", "filename", "file", "id"] if c in manifest)
    pc = next(c for c in ["split", "set", "partition"] if c in manifest)
    manifest[sc] = manifest[sc].astype(str).map(lambda x: sid(x))
    splits = dict(zip(manifest[sc], manifest[pc].astype(str).str.lower()))
    files = {sid(f.name): f for f in IGN_DIR.glob("*.tif")}
    model = tf.keras.models.load_model(MODEL, compile=False)
    h, w = norm.shape[:2]
    rows = []

    for name in CASES:
        if name not in files or splits.get(name) not in ("validation", "val", "valid"):
            raise RuntimeError(f"Missing validation ignition file: {name}")
        ign = tiff.imread(files[name]).astype(np.float32)
        ign[ign == -9999] = 0
        ign = ign[:, :-1]
        if ign.shape != (h, w):
            raise ValueError(f"Unexpected ignition shape for {name}: {ign.shape}")
        ign = ign[..., None]
        coords = np.argwhere(ign[..., 0] != 0)
        if len(coords) != 1:
            raise ValueError(f"{name}: expected one ignition pixel, found {len(coords)}")

        original = model.predict([norm[None], ign[None]], verbose=0)[0, ..., 0]
        zero = np.zeros_like(ign)
        no_ign = model.predict([norm[None], zero[None]], verbose=0)[0, ..., 0]

        # Move the ignition to a different, distant pixel for a controlled test.
        moved = np.zeros_like(ign)
        y, x = coords[0]
        new_y, new_x = (y + h // 3) % h, (x + w // 3) % w
        moved[new_y, new_x, 0] = ign[y, x, 0]
        moved_pred = model.predict([norm[None], moved[None]], verbose=0)[0, ..., 0]

        for variant, pred in [("zero_ignition", no_ign), ("moved_ignition", moved_pred)]:
            rows.append({
                "scenario": name,
                "variant": variant,
                "mean_abs_difference_vs_original": float(np.mean(np.abs(original - pred))),
                "max_abs_difference_vs_original": float(np.max(np.abs(original - pred))),
                "correlation_vs_original": float(np.corrcoef(original.ravel(), pred.ravel())[0, 1]),
                "original_mean": float(original.mean()),
                "variant_mean": float(pred.mean()),
                "original_max": float(original.max()),
                "variant_max": float(pred.max()),
            })
        print(f"Finished {name}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ignition_ablation_results.csv", index=False)
    print("\nIGNITION ABLATION RESULTS")
    print(df.to_string(index=False))
    print("\nSaved:", OUT / "ignition_ablation_results.csv")

if __name__ == "__main__":
    main()
