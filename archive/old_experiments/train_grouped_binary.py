"""
Binary grouped training for the wildfire CNN.

Run from the project root:
    python code/train_grouped_binary.py

Expected project layout:
    GeoTiff120.tif
    dataset/grouped_split_manifest.csv
    dataset/Ignition_points/*.tif
    dataset/Burned area/*.tif

This preserves the original CNN feature inputs and convolutional architecture,
but changes the target to binary fire/no-fire and uses weighted binary
cross-entropy to address severe pixel-class imbalance.
"""

from pathlib import Path
import os
import re
import json
import random

import numpy as np
import pandas as pd
import tifffile as tiff
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam


# --------------------------- Configuration ---------------------------

ROOT = Path(__file__).resolve().parents[1]
FIXED_INPUT_PATH = ROOT / "GeoTiff120.tif"
IGNITION_DIR = ROOT / "dataset" / "Ignition_points"
TARGET_DIR = ROOT / "dataset" / "Burned area"
MANIFEST_PATH = ROOT / "dataset" / "grouped_split_manifest.csv"

OUTPUT_DIR = ROOT / "results_linux" / "grouped_binary_training"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 8
MAX_EPOCHS = 200
EARLY_STOPPING_PATIENCE = 20
LR = 0.00005

# Cap the negative/positive ratio so rare positive pixels matter,
# without applying the full ~400:1 class ratio immediately.
MAX_POS_WEIGHT = 200.0


# ------------------------------ Reproducibility ------------------------------

os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ------------------------------ File matching ------------------------------

def scenario_id_from_filename(filename: str) -> str:
    """Return the shared scenario prefix before the descriptive suffix."""
    stem = Path(filename).stem
    for suffix in ("__Ignition", "__Crown Fire Activity", "__Burned area",
                   "_Ignition", "_Crown Fire Activity"):
        if stem.endswith(suffix):
            return stem[:-len(suffix)]
    # Also tolerate files whose suffix is separated by a single underscore.
    match = re.match(r"^(.*?)(?:__|_)(?:Ignition|Crown Fire Activity|Burned area)$",
                     stem, flags=re.IGNORECASE)
    return match.group(1) if match else stem


def index_tiffs(folder: Path):
    files = list(folder.glob("*.tif")) + list(folder.glob("*.tiff"))
    indexed = {}
    for path in files:
        key = scenario_id_from_filename(path.name)
        if key in indexed:
            raise RuntimeError(f"Duplicate scenario ID '{key}' in {folder}")
        indexed[key] = path
    return indexed


def find_column(df, candidates, description):
    for name in candidates:
        if name in df.columns:
            return name
    raise ValueError(
        f"Cannot identify {description} column in manifest. "
        f"Available columns: {list(df.columns)}"
    )


# ------------------------------ Preprocessing ------------------------------

def load_fixed_layers():
    arr = tiff.imread(FIXED_INPUT_PATH).astype(np.float32)
    if arr.ndim != 3 or arr.shape[-1] != 8:
        raise ValueError(f"Expected fixed raster HxWx8, got {arr.shape}")

    # Match the original preprocessing: NoData -> 0, drop last column,
    # then min-max normalize each environmental band.
    arr[arr == -9999] = 0.0
    arr = arr[:, :-1, :]
    out = np.zeros_like(arr, dtype=np.float32)

    for band in range(arr.shape[-1]):
        layer = arr[:, :, band]
        lo = float(np.min(layer))
        hi = float(np.max(layer))
        if hi > lo:
            out[:, :, band] = (layer - lo) / (hi - lo)

    return out


def load_ignition(path, expected_shape):
    arr = tiff.imread(path).astype(np.float32)
    arr[arr == -9999] = 0.0
    arr = arr[:, :-1]
    if arr.shape != expected_shape:
        raise ValueError(f"Ignition shape mismatch in {path.name}: {arr.shape}")
    return arr[..., None]


def load_binary_target(path, expected_shape):
    arr = tiff.imread(path).astype(np.float32)
    # Both original target classes 1 and 2 mean crown-fire activity.
    # NoData/background is treated as 0, consistent with the original code.
    arr[arr == -9999] = 0.0
    arr = arr[:, :-1]
    if arr.shape != expected_shape:
        raise ValueError(f"Target shape mismatch in {path.name}: {arr.shape}")
    return (arr > 0).astype(np.float32)[..., None]


# ------------------------------ Data sequence ------------------------------

class WildfireSequence(tf.keras.utils.Sequence):
    def __init__(self, records, fixed_layers, batch_size, shuffle):
        super().__init__()
        self.records = list(records)
        self.fixed = fixed_layers
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = np.arange(len(self.records))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.records) / self.batch_size))

    def __getitem__(self, batch_index):
        batch_ids = self.indices[
            batch_index * self.batch_size:(batch_index + 1) * self.batch_size
        ]
        batch_records = [self.records[i] for i in batch_ids]
        b = len(batch_records)
        h, w, _ = self.fixed.shape

        x_fixed = np.broadcast_to(
            self.fixed[None, ...], (b, h, w, self.fixed.shape[-1])
        ).copy()
        x_ignition = np.empty((b, h, w, 1), dtype=np.float32)
        y = np.empty((b, h, w, 1), dtype=np.float32)

        for i, record in enumerate(batch_records):
            x_ignition[i] = load_ignition(record["ignition"], (h, w))
            y[i] = load_binary_target(record["target"], (h, w))

        return (x_fixed, x_ignition), y

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


# ------------------------------ Class balance ------------------------------

def calculate_positive_weight(records, expected_shape):
    positives = 0
    total = 0
    for record in records:
        target = load_binary_target(record["target"], expected_shape)
        positives += int(np.sum(target))
        total += int(target.size)

    negatives = total - positives
    if positives == 0:
        raise RuntimeError("Training split contains no positive fire pixels.")

    raw_ratio = negatives / positives
    weight = min(raw_ratio, MAX_POS_WEIGHT)

    print("\nTraining-pixel class balance")
    print(f"  Positive fire pixels: {positives:,}")
    print(f"  Negative/background pixels: {negatives:,}")
    print(f"  Positive prevalence: {100 * positives / total:.5f}%")
    print(f"  Raw negative/positive ratio: {raw_ratio:.2f}")
    print(f"  Applied positive-class weight: {weight:.2f}")

    return float(weight), positives, negatives


# ------------------------------ Model ------------------------------

def make_weighted_bce(pos_weight):
    @tf.keras.utils.register_keras_serializable(package="Wildfire")
    def weighted_binary_crossentropy(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        eps = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)

        loss = -(
            pos_weight * y_true * tf.math.log(y_pred)
            + (1.0 - y_true) * tf.math.log(1.0 - y_pred)
        )
        return tf.reduce_mean(loss, axis=[1, 2, 3])

    return weighted_binary_crossentropy


def create_model(pos_weight):
    input_fixed = layers.Input(shape=(464, 516, 8), name="fixed_environment")
    input_sparse = layers.Input(shape=(464, 516, 1), name="ignition")

    x = layers.Concatenate()([input_fixed, input_sparse])
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same",
                      dilation_rate=10)(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same",
                      dilation_rate=10)(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2DTranspose(64, (3, 3), activation="relu",
                               padding="same")(x)
    x = layers.UpSampling2D((2, 2))(x)
    x = layers.Conv2DTranspose(32, (3, 3), activation="relu",
                               padding="same")(x)
    x = layers.UpSampling2D((2, 2))(x)

    # Binary fire/no-fire output.
    output = layers.Conv2D(1, (1, 1), activation="sigmoid",
                           name="fire_probability")(x)

    model = models.Model(inputs=[input_fixed, input_sparse], outputs=output)
    model.compile(
        optimizer=Adam(learning_rate=LR),
        loss=make_weighted_bce(pos_weight),
        metrics=[
            tf.keras.metrics.Precision(name="precision_at_0_5"),
            tf.keras.metrics.Recall(name="recall_at_0_5"),
        ],
    )
    return model


# ------------------------------ Main ------------------------------

def main():
    print("TensorFlow:", tf.__version__)
    print("GPUs:", tf.config.list_physical_devices("GPU"))
    print("Project root:", ROOT)

    for path in (FIXED_INPUT_PATH, IGNITION_DIR, TARGET_DIR, MANIFEST_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    print("\nLoading fixed environmental layers...")
    fixed = load_fixed_layers()
    expected_shape = fixed.shape[:2]
    print("Fixed input shape:", fixed.shape)

    print("\nMatching ignition and target files...")
    ignition_index = index_tiffs(IGNITION_DIR)
    target_index = index_tiffs(TARGET_DIR)
    common = sorted(set(ignition_index) & set(target_index))

    if len(common) != len(ignition_index) or len(common) != len(target_index):
        missing_ign = sorted(set(target_index) - set(ignition_index))[:5]
        missing_target = sorted(set(ignition_index) - set(target_index))[:5]
        raise RuntimeError(
            f"File mismatch. Matched={len(common)}, "
            f"ignition-only examples={missing_target}, target-only examples={missing_ign}"
        )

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

    if manifest[scenario_col].duplicated().any():
        raise ValueError("Manifest contains duplicate scenario IDs.")

    split_map = dict(zip(manifest[scenario_col], manifest[split_col]))
    missing_manifest = sorted(set(common) - set(split_map))
    if missing_manifest:
        raise RuntimeError(f"{len(missing_manifest)} scenarios missing from split manifest.")

    records = []
    for sid in common:
        split = split_map[sid]
        if split in ("val", "valid"):
            split = "validation"
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Unexpected split '{split}' for {sid}")
        records.append({
            "scenario": sid,
            "split": split,
            "ignition": ignition_index[sid],
            "target": target_index[sid],
        })

    train_records = [r for r in records if r["split"] == "train"]
    val_records = [r for r in records if r["split"] == "validation"]
    test_records = [r for r in records if r["split"] == "test"]

    print(f"Matched scenarios: {len(records)}")
    print(f"Train: {len(train_records)}")
    print(f"Validation: {len(val_records)}")
    print(f"Test (not used during training): {len(test_records)})")

    if not train_records or not val_records or not test_records:
        raise RuntimeError("Train, validation, and test splits must all be non-empty.")

    pos_weight, positives, negatives = calculate_positive_weight(
        train_records, expected_shape
    )

    train_seq = WildfireSequence(train_records, fixed, BATCH_SIZE, shuffle=True)
    val_seq = WildfireSequence(val_records, fixed, BATCH_SIZE, shuffle=False)

    model = create_model(pos_weight)
    model.summary()

    best_path = OUTPUT_DIR / "best_grouped_binary_model.keras"
    final_path = OUTPUT_DIR / "final_grouped_binary_model.keras"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=8,
            min_lr=1e-7,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            str(OUTPUT_DIR / "training_history.csv")
        ),
    ]

    print("\nStarting binary grouped training...")
    history = model.fit(
        train_seq,
        validation_data=val_seq,
        epochs=MAX_EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    model.save(final_path)

    metadata = {
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "learning_rate": LR,
        "positive_weight": pos_weight,
        "training_positive_pixels": positives,
        "training_negative_pixels": negatives,
        "train_scenarios": len(train_records),
        "validation_scenarios": len(val_records),
        "test_scenarios_not_used_for_training": len(test_records),
        "best_model": str(best_path),
        "final_model": str(final_path),
        "target_definition": "target > 0 mapped to 1; background/NoData mapped to 0",
        "threshold": "Not fixed during training; choose using validation predictions",
    }
    with open(OUTPUT_DIR / "training_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nTraining finished.")
    print("Best checkpoint:", best_path)
    print("Final model:", final_path)
    print("History:", OUTPUT_DIR / "training_history.csv")
    print("Metadata:", OUTPUT_DIR / "training_metadata.json")
    print("\nNext: run validation threshold selection on the best checkpoint.")
    print("Do not evaluate the test split until the model and threshold are finalized.")


if __name__ == "__main__":
    main()
