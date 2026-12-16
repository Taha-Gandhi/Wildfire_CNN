
import os
import random
import numpy as np
import pandas as pd
import tifffile as tiff
import tensorflow as tf

from pathlib import Path
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
    CSVLogger
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path("/mnt/f/Taha/Wildfire_CNN")

FIXED_INPUT_PATH = BASE_DIR / "GeoTiff120.tif"
IGNITION_DIR = BASE_DIR / "dataset" / "Ignition_points"
TARGET_DIR = BASE_DIR / "dataset" / "Burned area"
MANIFEST_PATH = BASE_DIR / "dataset" / "grouped_split_manifest.csv"

OUTPUT_DIR = BASE_DIR / "results_linux" / "grouped_training"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 8
EPOCHS = 200
LEARNING_RATE = 0.00005
SEED = 42

# Reproducibility
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ============================================================
# 2. GPU CONFIGURATION
# ============================================================

gpus = tf.config.list_physical_devices("GPU")
print("GPUs detected:", gpus)

for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# ============================================================
# 3. LOAD AND NORMALIZE FIXED ENVIRONMENTAL INPUT
# ============================================================

print("\nLoading fixed environmental layers...")

fixed = tiff.imread(FIXED_INPUT_PATH).astype(np.float32)
fixed = fixed[:, :-1, :]  # Remove final column

fixed[fixed == -9999] = 0

# Same per-band min-max normalization as original code
for i in range(fixed.shape[2]):
    band = fixed[:, :, i]
    min_val = np.min(band)
    max_val = np.max(band)

    if max_val != min_val:
        fixed[:, :, i] = (band - min_val) / (max_val - min_val)
    else:
        fixed[:, :, i] = 0

print("Fixed input shape:", fixed.shape)

# ============================================================
# 4. MATCH IGNITION AND TARGET FILES BY SCENARIO NAME
# ============================================================

print("\nMatching ignition and target files...")

ignition_files = {
    p.name.replace("__Ignition.tif", ""): p
    for p in IGNITION_DIR.glob("*.tif")
}

target_files = {
    p.name.replace("__Crown Fire Activity.tif", ""): p
    for p in TARGET_DIR.glob("*.tif")
}

common_scenarios = set(ignition_files) & set(target_files)

if len(ignition_files) != len(target_files):
    print("WARNING: Different numbers of ignition and target files.")

if set(ignition_files) != set(target_files):
    raise ValueError("Ignition and target scenario filenames do not match.")

print("Matched scenarios:", len(common_scenarios))

# ============================================================
# 5. LOAD GROUPED SPLIT MANIFEST
# ============================================================

manifest = pd.read_csv(MANIFEST_PATH)

required_columns = {"scenario", "branch", "split"}
if not required_columns.issubset(manifest.columns):
    raise ValueError(
        f"Manifest must contain columns: {required_columns}"
    )

if manifest["scenario"].duplicated().any():
    raise ValueError("Duplicate scenarios found in manifest.")

if set(manifest["scenario"]) != common_scenarios:
    raise ValueError("Manifest scenarios do not match available TIFF files.")

# Verify no branch appears in multiple splits
branch_overlap = manifest.groupby("branch")["split"].nunique()
if (branch_overlap > 1).any():
    raise ValueError("Branch leakage detected!")

splits = {
    name: manifest.loc[manifest["split"] == name, "scenario"].tolist()
    for name in ["train", "validation", "test"]
}

for name, scenarios in splits.items():
    print(f"{name}: {len(scenarios)} scenarios")

if any(len(splits[name]) == 0 for name in splits):
    raise ValueError("One or more splits are empty.")

# ============================================================
# 6. DATA GENERATOR
# ============================================================

class FireDataGenerator(tf.keras.utils.Sequence):

    def __init__(self, scenarios, batch_size, shuffle=False):
        super().__init__()

        self.scenarios = list(scenarios)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = np.arange(len(self.scenarios))

        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.scenarios) / self.batch_size))

    def __getitem__(self, index):

        batch_indices = self.indices[
            index * self.batch_size:
            (index + 1) * self.batch_size
        ]

        batch_scenarios = [
            self.scenarios[i] for i in batch_indices
        ]

        batch_ignition = []
        batch_targets = []

        for scenario in batch_scenarios:

            ignition = tiff.imread(
                ignition_files[scenario]
            ).astype(np.float32)

            target = tiff.imread(
                target_files[scenario]
            ).astype(np.float32)

            ignition[ignition == -9999] = 0
            target[target == -9999] = 0

            # Remove final column and add channel dimension
            ignition = ignition[:, :-1, np.newaxis]
            target = target[:, :-1, np.newaxis]

            batch_ignition.append(ignition)
            batch_targets.append(target)

        X_sparse = np.stack(batch_ignition)
        Y = np.stack(batch_targets)

        # Repeat fixed environmental input only for this batch
        X_fixed = np.repeat(
            fixed[np.newaxis, ...],
            len(batch_scenarios),
            axis=0
        )

        return (X_fixed, X_sparse), Y

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


train_gen = FireDataGenerator(
    splits["train"], BATCH_SIZE, shuffle=True
)

val_gen = FireDataGenerator(
    splits["validation"], BATCH_SIZE, shuffle=False
)

# ============================================================
# 7. CNN ARCHITECTURE
# ============================================================

def create_model():

    input_fixed = layers.Input(shape=(464, 516, 8))
    input_sparse = layers.Input(shape=(464, 516, 1))

    x = layers.Concatenate()([input_fixed, input_sparse])

    x = layers.Conv2D(
        32, (3, 3), activation="relu",
        padding="same", dilation_rate=10
    )(x)

    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(
        64, (3, 3), activation="relu",
        padding="same", dilation_rate=10
    )(x)

    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2DTranspose(
        64, (3, 3), activation="relu", padding="same"
    )(x)

    x = layers.UpSampling2D((2, 2))(x)

    x = layers.Conv2DTranspose(
        32, (3, 3), activation="relu", padding="same"
    )(x)

    x = layers.UpSampling2D((2, 2))(x)

    output = layers.Conv2D(
        1, (1, 1), activation="linear"
    )(x)

    model = models.Model(
        inputs=[input_fixed, input_sparse],
        outputs=output
    )

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="mse",
        metrics=["mae"]
    )

    return model


# ============================================================
# 8. CREATE AND TRAIN MODEL
# ============================================================

model = create_model()
model.summary()

best_model_path = OUTPUT_DIR / "best_grouped_model.keras"

callbacks = [
    ModelCheckpoint(
        filepath=str(best_model_path),
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    ),

    EarlyStopping(
        monitor="val_loss",
        patience=20,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=8,
        min_lr=1e-7,
        verbose=1
    ),

    CSVLogger(
        str(OUTPUT_DIR / "training_history.csv")
    )
]

print("\nStarting grouped training...")

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# ============================================================
# 9. SAVE FINAL MODEL AND TRAINING HISTORY
# ============================================================

model.save(OUTPUT_DIR / "final_grouped_model.keras")

pd.DataFrame(history.history).to_csv(
    OUTPUT_DIR / "training_history_complete.csv",
    index=False
)

print("\nTRAINING FINISHED")
print("Best model:", best_model_path)
print("Final model:", OUTPUT_DIR / "final_grouped_model.keras")
print("History:", OUTPUT_DIR / "training_history.csv")
