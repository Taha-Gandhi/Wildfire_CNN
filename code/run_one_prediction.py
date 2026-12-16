
import os
import numpy as np
import tifffile
import tensorflow as tf

# Paths
ROOT = r"D:\Thesis\Wildfire_CNN"
MODEL_PATH = os.path.join(ROOT, "Prediction_model.h5")
ENV_PATH = os.path.join(ROOT, "GeoTiff120.tif")
IGNITION_DIR = os.path.join(ROOT, "dataset", "Ignition_points")
OUTPUT_DIR = os.path.join(ROOT, "results")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load model
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

# Load environmental layers
print("Loading environmental layers...")
env = tifffile.imread(ENV_PATH).astype(np.float32)
env = env[:, :-1, :]

# Replace NoData
env[env == -9999] = 0

# Normalize each environmental layer (same approach as training code)
for i in range(env.shape[-1]):
    layer = env[:, :, i]
    min_val = np.min(layer)
    max_val = np.max(layer)

    if max_val > min_val:
        env[:, :, i] = (layer - min_val) / (max_val - min_val)
    else:
        env[:, :, i] = 0

env = np.expand_dims(env, axis=0)

# Select first ignition map
ignition_files = sorted(
    f for f in os.listdir(IGNITION_DIR) if f.lower().endswith(".tif")
)

if not ignition_files:
    raise RuntimeError("No ignition TIFF files found.")

ignition_name = ignition_files[0]
ignition_path = os.path.join(IGNITION_DIR, ignition_name)

print("Selected ignition:", ignition_name)

ignition = tifffile.imread(ignition_path).astype(np.float32)
ignition = ignition[:, :-1]
ignition[ignition == -9999] = 0
ignition = np.expand_dims(ignition, axis=(0, -1))

# Predict
print("Running prediction...")
prediction = model.predict([env, ignition], verbose=1)
prediction = prediction[0, :, :, 0]

# Save output
output_path = os.path.join(
    OUTPUT_DIR, "prediction_" + ignition_name
)

tifffile.imwrite(output_path, prediction.astype(np.float32))

print("\nPrediction completed!")
print("Output:", output_path)
print("Prediction shape:", prediction.shape)
print("Minimum:", float(prediction.min()))
print("Maximum:", float(prediction.max()))
print("Mean:", float(prediction.mean()))
