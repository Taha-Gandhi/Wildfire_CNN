### RUNS PREDICTIONS

import os
import numpy as np
import tensorflow as tf
import tifffile as tiff

# Load the saved model
model_path = "Prediction_model.h5"
model = tf.keras.models.load_model(model_path, custom_objects={'mse': tf.keras.losses.MeanSquaredError()})

# Load the fixed input layers (already preprocessed and normalized)
fixed_input_path = ".../GeoTiff120.tif"
fixed_input_layers = tiff.imread(fixed_input_path)  # Shape: (464, 517, 8)
fixed_input_layers = fixed_input_layers[:, :-1, :]  # Shape: (464, 516, 8)

def preprocess_layer(layer):
    layer[layer == -9999] = 0
    return layer

def normalize_layers(fixed_input_layers):
    normalized_layers = np.zeros_like(fixed_input_layers, dtype=float)
    for i in range(fixed_input_layers.shape[2]):
        layer = fixed_input_layers[:, :, i]
        min_val, max_val = np.min(layer), np.max(layer)
        normalized_layers[:, :, i] = (layer - min_val) / (max_val - min_val) if max_val != min_val else np.zeros_like(layer)
    return normalized_layers

fixed_input_layers = preprocess_layer(fixed_input_layers)
fixed_input_layers = normalize_layers(fixed_input_layers)

# Define the input folder and output folder
input_folder = r"...\Ignition_points"
output_folder = r"...\Predicted_Burned area"

# Make sure the output folder exists
os.makedirs(output_folder, exist_ok=True)

# Loop through each ignition file in the input folder
for filename in os.listdir(input_folder):
    if filename.endswith(".tif"):  # Process only .tif files
        new_ignition_path = os.path.join(input_folder, filename)
        
        # Load the ignition point layer
        new_ignition_layer = tiff.imread(new_ignition_path)  # Shape: (464, 517)
        new_ignition_layer = new_ignition_layer[:, :-1]  # Shape changed to: (464, 516)

        new_ignition_layer = preprocess_layer(new_ignition_layer)
        new_ignition_layer = np.expand_dims(new_ignition_layer, axis=-1)  # Add channel dimension
        new_ignition_layer = np.expand_dims(new_ignition_layer, axis=0)  # Add batch dimension

        # Replicate the fixed input for prediction
        new_fixed_input = np.expand_dims(fixed_input_layers, axis=0)  # Batch dimension

        # Predict using the trained model
        predicted_output = model.predict([new_fixed_input, new_ignition_layer])

        # Reshape the predicted output for visualization or storage
        predicted_output = np.squeeze(predicted_output)  # Remove batch and channel dimensions

        # Define the output path for this prediction
        output_path = os.path.join(output_folder, f"Predicted_Crown_Fire_Activity_Shuffled{filename}")

        # Save the predicted output as a new TIF file
        tiff.imwrite(output_path, predicted_output.astype(np.float32))

        print(f"Prediction for {filename} saved to: {output_path}")
