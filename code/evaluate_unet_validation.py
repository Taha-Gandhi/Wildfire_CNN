"""
Evaluate the best ignition-aware U-Net checkpoint on validation scenarios only.

Run from project root:
    python code/evaluate_unet_validation.py

Outputs:
    results_linux/unet_ignition/validation_threshold_sweep.csv
    results_linux/unet_ignition/validation_scenario_metrics.csv
    results_linux/unet_ignition/validation_evaluation_summary.json
"""
from pathlib import Path
import re, json
import numpy as np
import pandas as pd
import tifffile as tiff
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
FIXED_PATH = ROOT / "GeoTiff120.tif"
IGN_DIR = ROOT / "dataset" / "Ignition_points"
TARGET_DIR = ROOT / "dataset" / "Burned area"
MANIFEST_PATH = ROOT / "dataset" / "grouped_split_manifest.csv"
MODEL_PATH = ROOT / "results_linux" / "unet_ignition" / "best_unet_ignition.keras"
OUT_DIR = ROOT / "results_linux" / "unet_ignition"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SIGMAS = (8.0, 24.0)
THRESHOLDS = np.array([
    0.90, 0.91, 0.92, 0.93, 0.94, 0.95,
    0.96, 0.97, 0.98, 0.99, 0.995, 0.999
])

def get_sid(filename):
    stem = Path(filename).stem
    for suffix in ("__Ignition", "__Crown Fire Activity", "__Burned area",
                   "_Ignition", "_Crown Fire Activity"):
        if stem.endswith(suffix):
            return stem[:-len(suffix)]
    m = re.match(r"^(.*?)(?:__|_)(?:Ignition|Crown Fire Activity|Burned area)$",
                 stem, flags=re.IGNORECASE)
    return m.group(1) if m else stem

def index_tiffs(folder):
    result = {}
    for p in list(folder.glob("*.tif")) + list(folder.glob("*.tiff")):
        key = get_sid(p.name)
        if key in result:
            raise RuntimeError(f"Duplicate scenario ID {key} in {folder}")
        result[key] = p
    return result

def find_col(df, candidates, what):
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Could not identify {what} column. Found {list(df.columns)}")

def load_fixed():
    x = tiff.imread(FIXED_PATH).astype(np.float32)
    if x.ndim != 3 or x.shape[-1] != 8:
        raise ValueError(f"Expected HxWx8 fixed raster, got {x.shape}")
    x[x == -9999] = 0.0
    x = x[:, :-1, :]
    out = np.zeros_like(x, dtype=np.float32)
    for k in range(x.shape[-1]):
        a = x[:, :, k]
        lo, hi = float(a.min()), float(a.max())
        if hi > lo:
            out[:, :, k] = (a - lo) / (hi - lo)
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
        raise ValueError("Ignition mask has no non-zero pixels")
    yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
    min_d2 = np.full(mask.shape, np.inf, dtype=np.float32)
    for y0, x0 in coords:
        min_d2 = np.minimum(min_d2, (yy-y0)**2 + (xx-x0)**2)
    channels = [mask]
    for sigma in SIGMAS:
        channels.append(np.exp(-min_d2/(2*sigma*sigma)).astype(np.float32))
    return np.stack(channels, axis=-1)

def load_target(path, shape):
    a = tiff.imread(path).astype(np.float32)
    a[a == -9999] = 0.0
    a = a[:, :-1]
    if a.shape != shape:
        raise ValueError(f"Target shape mismatch: {path.name}, {a.shape}")
    return (a > 0).astype(np.uint8)

def scores(y, p, threshold):
    pred = p >= threshold
    tp = int(np.logical_and(y == 1, pred).sum())
    fp = int(np.logical_and(y == 0, pred).sum())
    fn = int(np.logical_and(y == 1, ~pred).sum())
    tn = int(np.logical_and(y == 0, ~pred).sum())
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    iou = tp/(tp+fp+fn) if tp+fp+fn else 0.0
    fpr = fp/(fp+tn) if fp+tn else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=precision,
                recall=recall, f1=f1, iou=iou, false_positive_rate=fpr)

def main():
    print("TensorFlow:", tf.__version__)
    print("Loading fixed raster and best checkpoint...")
    fixed = load_fixed()
    shape = fixed.shape[:2]
    ign, tgt = index_tiffs(IGN_DIR), index_tiffs(TARGET_DIR)
    if set(ign) != set(tgt):
        raise RuntimeError("Ignition and target scenario IDs do not match.")

    df = pd.read_csv(MANIFEST_PATH)
    sid_col = find_col(df, ["scenario_id", "scenario", "filename", "file", "id"], "scenario ID")
    split_col = find_col(df, ["split", "set", "partition"], "split")
    df[sid_col] = df[sid_col].astype(str).map(lambda s: get_sid(Path(s).name))
    split_map = dict(zip(df[sid_col], df[split_col].astype(str).str.lower().str.strip()))
    val_ids = []
    for sid in sorted(ign):
        split = split_map.get(sid, "")
        if split in ("val", "valid"):
            split = "validation"
        if split == "validation":
            val_ids.append(sid)
    print(f"Validation scenarios: {len(val_ids)}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Best checkpoint not found: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    scenario_data = []
    for i, sid in enumerate(val_ids, 1):
        mask = load_ignition(ign[sid], shape)
        features = make_ignition_channels(mask)
        x = np.concatenate([fixed, features], axis=-1)[None, ...]
        y = load_target(tgt[sid], shape)
        p = model.predict(x, verbose=0)[0, ..., 0].astype(np.float32)
        if p.shape != shape:
            raise ValueError(f"Prediction shape mismatch for {sid}: {p.shape}")
        scenario_data.append((sid, y, p))
        if i % 10 == 0 or i == len(val_ids):
            print(f"Predicted {i}/{len(val_ids)} validation scenarios")

    threshold_rows = []
    for th in THRESHOLDS:
        per_scene = [scores(y, p, float(th)) for _, y, p in scenario_data]
        macro = pd.DataFrame(per_scene)
        # Primary selection metric: macro F1 over validation scenarios containing fire.
        fire_indices = [i for i, (_, y, _) in enumerate(scenario_data) if int(y.sum()) > 0]
        fire_metrics = macro.iloc[fire_indices] if fire_indices else macro
        # Micro metrics aggregate counts across all pixels/scenarios.
        totals = {k: int(macro[k].sum()) for k in ("tp", "fp", "fn", "tn")}
        micro = scores_from_counts(totals)
        threshold_rows.append({
            "threshold": float(th),
            "macro_precision_fire_scenarios": float(fire_metrics["precision"].mean()),
            "macro_recall_fire_scenarios": float(fire_metrics["recall"].mean()),
            "macro_f1_fire_scenarios": float(fire_metrics["f1"].mean()),
            "macro_iou_fire_scenarios": float(fire_metrics["iou"].mean()),
            "micro_precision": micro["precision"],
            "micro_recall": micro["recall"],
            "micro_f1": micro["f1"],
            "micro_iou": micro["iou"],
            "micro_false_positive_rate": micro["false_positive_rate"],
            **{f"micro_{k}": v for k, v in totals.items()}
        })
    sweep = pd.DataFrame(threshold_rows)
    sweep.to_csv(OUT_DIR / "validation_threshold_sweep.csv", index=False)

    # Select threshold on validation only, using macro F1 across fire-containing scenes.
    best_row = sweep.sort_values(
        ["macro_f1_fire_scenarios", "macro_iou_fire_scenarios"],
        ascending=False
    ).iloc[0]
    best_th = float(best_row["threshold"])
    scene_rows = []
    for sid, y, p in scenario_data:
        m = scores(y, p, best_th)
        scene_rows.append({
            "scenario_id": sid, "actual_fire_pixels": int(y.sum()),
            "predicted_fire_pixels": int((p >= best_th).sum()),
            "mean_probability": float(p.mean()), "max_probability": float(p.max()),
            **m
        })
    scene_df = pd.DataFrame(scene_rows)
    scene_df.to_csv(OUT_DIR / "validation_scenario_metrics.csv", index=False)

    summary = {
        "checkpoint": str(MODEL_PATH),
        "validation_scenarios": len(val_ids),
        "threshold_selection": "maximum macro F1 across validation scenarios containing fire",
        "selected_threshold": best_th,
        "selected_threshold_metrics": best_row.to_dict(),
        "warning": "Validation metrics are for threshold selection/model diagnostics, not independent test performance."
    }
    (OUT_DIR / "validation_evaluation_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nVALIDATION RESULTS")
    print(sweep[["threshold", "macro_precision_fire_scenarios",
                 "macro_recall_fire_scenarios", "macro_f1_fire_scenarios",
                 "micro_precision", "micro_recall", "micro_f1"]].to_string(index=False))
    print(f"\nSelected validation threshold: {best_th:.2f}")
    print("Saved threshold sweep, per-scenario metrics and summary to:", OUT_DIR)

def scores_from_counts(c):
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    iou = tp/(tp+fp+fn) if tp+fp+fn else 0.0
    fpr = fp/(fp+tn) if fp+tn else 0.0
    return dict(precision=precision, recall=recall, f1=f1, iou=iou,
                false_positive_rate=fpr)

if __name__ == "__main__":
    main()
