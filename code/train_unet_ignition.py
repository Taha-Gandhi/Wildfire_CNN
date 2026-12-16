"""
Ignition-aware U-Net experiment for wildfire crown-fire segmentation.

Run from project root:
    python code/train_unet_ignition.py

Uses the existing branch-grouped manifest. The test split is not used.
Inputs: 8 environmental bands + ignition point + two Gaussian ignition
proximity channels. Targets: binary crown-fire activity (original values 1 or 2).
"""

from pathlib import Path
import os, re, json, random
import numpy as np
import pandas as pd
import tifffile as tiff
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam

ROOT = Path(__file__).resolve().parents[1]
FIXED_PATH = ROOT / "GeoTiff120.tif"
IGN_DIR = ROOT / "dataset" / "Ignition_points"
TARGET_DIR = ROOT / "dataset" / "Burned area"
MANIFEST_PATH = ROOT / "dataset" / "grouped_split_manifest.csv"
OUT_DIR = ROOT / "results_linux" / "unet_ignition"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 2
EPOCHS = 150
LR = 1e-4
PATIENCE = 18
MAX_POS_WEIGHT = 100.0
GAUSSIAN_SIGMAS = (8.0, 24.0)

os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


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
        raise ValueError(f"Expected HxWx8 environmental raster, got {x.shape}")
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
        raise ValueError(f"Ignition shape mismatch {path.name}: {a.shape}")
    # Input files are sparse one-pixel ignition masks.
    return (a != 0).astype(np.float32)


def make_ignition_channels(mask):
    """Point mask plus Gaussian proximity to the nearest ignition pixel."""
    coords = np.argwhere(mask > 0)
    if len(coords) == 0:
        raise ValueError("Ignition mask contains no ignition pixels")
    yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
    # Use the nearest ignition pixel, so scenarios with multiple ignition
    # pixels are represented without losing any ignition locations.
    min_d2 = np.full(mask.shape, np.inf, dtype=np.float32)
    for y0, x0 in coords:
        d2 = (yy - y0) ** 2 + (xx - x0) ** 2
        min_d2 = np.minimum(min_d2, d2)
    channels = [mask]
    for sigma in GAUSSIAN_SIGMAS:
        g = np.exp(-min_d2 / (2.0 * sigma * sigma)).astype(np.float32)
        channels.append(g)
    return np.stack(channels, axis=-1)


def load_target(path, shape):
    a = tiff.imread(path).astype(np.float32)
    a[a == -9999] = 0.0
    a = a[:, :-1]
    if a.shape != shape:
        raise ValueError(f"Target shape mismatch {path.name}: {a.shape}")
    return (a > 0).astype(np.float32)[..., None]


class FireSequence(tf.keras.utils.Sequence):
    def __init__(self, records, fixed, batch_size, shuffle):
        super().__init__()
        self.records = records
        self.fixed = fixed
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = np.arange(len(records))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.records) / self.batch_size))

    def __getitem__(self, idx):
        ids = self.indices[idx*self.batch_size:(idx+1)*self.batch_size]
        batch = [self.records[i] for i in ids]
        b, (h, w) = len(batch), self.fixed.shape[:2]
        x = np.empty((b, h, w, 11), dtype=np.float32)
        y = np.empty((b, h, w, 1), dtype=np.float32)
        for i, r in enumerate(batch):
            mask = load_ignition(r["ignition"], (h, w))
            ignition_features = make_ignition_channels(mask)
            x[i] = np.concatenate([self.fixed, ignition_features], axis=-1)
            y[i] = load_target(r["target"], (h, w))
        return x, y

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


def count_training_pixels(records, shape):
    pos = 0
    total = 0
    for r in records:
        y = load_target(r["target"], shape)
        pos += int(y.sum())
        total += int(y.size)
    neg = total - pos
    if pos == 0:
        raise RuntimeError("No positive fire pixels in training split.")
    return min(neg / pos, MAX_POS_WEIGHT), pos, neg


def build_unet(pos_weight):
    inputs = layers.Input((464, 516, 11), name="environment_and_ignition")

    def block(x, filters, name):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                          name=f"{name}_conv1")(x)
        x = layers.BatchNormalization(name=f"{name}_bn1")(x)
        x = layers.Activation("relu", name=f"{name}_relu1")(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                          name=f"{name}_conv2")(x)
        x = layers.BatchNormalization(name=f"{name}_bn2")(x)
        return layers.Activation("relu", name=f"{name}_relu2")(x)

    # Width 516 is not divisible by 16. Pad internally to 528 for the
    # four U-Net pooling stages, then crop the prediction back to 516.
    padded_inputs = layers.ZeroPadding2D(
        padding=((0, 0), (0, 12)), name="pad_width_to_528"
    )(inputs)
    c1 = block(padded_inputs, 16, "enc1")
    p1 = layers.MaxPooling2D(2)(c1)
    c2 = block(p1, 32, "enc2")
    p2 = layers.MaxPooling2D(2)(c2)
    c3 = block(p2, 64, "enc3")
    p3 = layers.MaxPooling2D(2)(c3)
    c4 = block(p3, 128, "enc4")
    p4 = layers.MaxPooling2D(2)(c4)

    b = block(p4, 256, "bottleneck")

    u4 = layers.UpSampling2D(2, interpolation="bilinear")(b)
    u4 = layers.Concatenate()([u4, c4])
    d4 = block(u4, 128, "dec4")

    u3 = layers.UpSampling2D(2, interpolation="bilinear")(d4)
    u3 = layers.Concatenate()([u3, c3])
    d3 = block(u3, 64, "dec3")

    u2 = layers.UpSampling2D(2, interpolation="bilinear")(d3)
    u2 = layers.Concatenate()([u2, c2])
    d2 = block(u2, 32, "dec2")

    u1 = layers.UpSampling2D(2, interpolation="bilinear")(d2)
    u1 = layers.Concatenate()([u1, c1])
    d1 = block(u1, 16, "dec1")

    outputs = layers.Conv2D(1, 1, activation="sigmoid",
                            name="fire_probability_padded")(d1)
    outputs = layers.Cropping2D(
        cropping=((0, 0), (0, 12)), name="crop_to_original_width"
    )(outputs)
    model = models.Model(inputs, outputs, name="IgnitionAware_UNet")

    # Weighted BCE plus soft Dice loss: BCE handles per-pixel errors;
    # Dice encourages overlap despite sparse fire pixels.
    @tf.keras.utils.register_keras_serializable(package="Wildfire")
    def bce_dice(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(
            tf.cast(y_pred, tf.float32),
            tf.keras.backend.epsilon(),
            1.0 - tf.keras.backend.epsilon()
        )
        bce_map = -(
            pos_weight * y_true * tf.math.log(y_pred)
            + (1.0 - y_true) * tf.math.log(1.0 - y_pred)
        )
        bce = tf.reduce_mean(bce_map, axis=[1, 2, 3])
        intersection = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
        denominator = tf.reduce_sum(y_true + y_pred, axis=[1, 2, 3])
        dice = (2.0 * intersection + 1.0) / (denominator + 1.0)
        return bce + (1.0 - dice)

    model.compile(
        optimizer=Adam(learning_rate=LR),
        loss=bce_dice,
        metrics=[
            tf.keras.metrics.Precision(name="precision_at_0_5"),
            tf.keras.metrics.Recall(name="recall_at_0_5"),
        ],
    )
    return model


def main():
    print("TensorFlow:", tf.__version__)
    print("GPUs:", tf.config.list_physical_devices("GPU"))
    print("Loading fixed layers...")
    fixed = load_fixed()
    shape = fixed.shape[:2]
    print("Fixed layers:", fixed.shape)

    ign = index_tiffs(IGN_DIR)
    tgt = index_tiffs(TARGET_DIR)
    common = sorted(set(ign) & set(tgt))
    if set(ign) != set(tgt):
        raise RuntimeError("Ignition and target scenario IDs do not match.")

    df = pd.read_csv(MANIFEST_PATH)
    sid_col = find_col(df, ["scenario_id", "scenario", "filename", "file", "id"], "scenario ID")
    split_col = find_col(df, ["split", "set", "partition"], "split")
    df[sid_col] = df[sid_col].astype(str).map(lambda s: get_sid(Path(s).name))
    split_map = dict(zip(df[sid_col], df[split_col].astype(str).str.lower().str.strip()))

    records = []
    for sid in common:
        split = split_map.get(sid, "")
        if split in ("val", "valid"):
            split = "validation"
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Unknown split for {sid}: {split}")
        records.append({"id": sid, "split": split, "ignition": ign[sid], "target": tgt[sid]})

    train = [r for r in records if r["split"] == "train"]
    val = [r for r in records if r["split"] == "validation"]
    test = [r for r in records if r["split"] == "test"]
    print(f"Scenarios: train={len(train)}, validation={len(val)}, test={len(test)} (test held out)")

    # Verify every scenario has at least one ignition pixel. Multiple
    # ignition pixels are supported by the input-channel construction.
    multi_ignition = 0
    for r in records:
        m = load_ignition(r["ignition"], shape)
        n_ign = int(m.sum())
        if n_ign == 0:
            raise ValueError(f"{r['id']} has no ignition pixels.")
        if n_ign > 1:
            multi_ignition += 1
    print(f"Scenarios with multiple ignition pixels: {multi_ignition}")

    pos_weight, pos, neg = count_training_pixels(train, shape)
    print(f"Training fire pixels={pos:,}; background={neg:,}; positive weight={pos_weight:.2f}")

    train_seq = FireSequence(train, fixed, BATCH_SIZE, True)
    val_seq = FireSequence(val, fixed, BATCH_SIZE, False)
    model = build_unet(pos_weight)
    model.summary()

    best_path = OUT_DIR / "best_unet_ignition.keras"
    final_path = OUT_DIR / "final_unet_ignition.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(best_path), monitor="val_loss", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=7, min_lr=1e-7, verbose=1
        ),
        tf.keras.callbacks.CSVLogger(str(OUT_DIR / "training_history.csv")),
    ]

    print("Starting ignition-aware U-Net training...")
    history = model.fit(
        train_seq, validation_data=val_seq, epochs=EPOCHS,
        callbacks=callbacks, verbose=1
    )
    model.save(final_path)

    metadata = {
        "architecture": "U-Net encoder-decoder with skip connections",
        "input_channels": [
            "8 normalized environmental bands",
            "binary ignition mask",
            "Gaussian ignition proximity sigma=8 pixels",
            "Gaussian ignition proximity sigma=24 pixels",
        ],
        "target": "binary; original crown-fire values >0 mapped to 1",
        "loss": "weighted binary cross-entropy + soft Dice loss",
        "positive_weight": pos_weight,
        "batch_size": BATCH_SIZE,
        "learning_rate": LR,
        "train_scenarios": len(train),
        "validation_scenarios": len(val),
        "test_scenarios_held_out": len(test),
        "test_used_for_training_or_selection": False,
        "best_checkpoint": str(best_path),
        "final_model": str(final_path),
    }
    (OUT_DIR / "training_metadata.json").write_text(json.dumps(metadata, indent=2))
    print("Training finished.")
    print("Best checkpoint:", best_path)
    print("Final model:", final_path)
    print("History:", OUT_DIR / "training_history.csv")


if __name__ == "__main__":
    main()
