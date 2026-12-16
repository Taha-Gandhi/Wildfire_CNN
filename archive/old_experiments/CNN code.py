### TRAINS THE CNN

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import tifffile as tiff
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

# Load the fixed input layers
fixed_input_path = ".../GeoTiff120.tif"
fixed_input_layers = tiff.imread(fixed_input_path)  
# Remove the last column to make it match with the CNN dimensions
fixed_input_layers = fixed_input_layers[:, :-1, :] 
# print(f"Shape of GeoTIFF data: {fixed_input_layers.shape}")

# Paths for variable input (ignition points) and output
ignition_points_folder = ".../ignition_points"
crown_fire_activities_folder = ".../Burned area"

# Get sorted file lists for ignition points and outputs
ignition_files = sorted([os.path.join(ignition_points_folder, f) for f in os.listdir(ignition_points_folder) if f.endswith(".tif")])
crown_fire_files = sorted([os.path.join(crown_fire_activities_folder, f) for f in os.listdir(crown_fire_activities_folder) if f.endswith(".tif")])

# Normalization for fixed_input_layers
def normalize_layers(fixed_input_layers):
    """Normalizes each of the 8 layers in the input array to the range 0-1.
    Args:
        fixed_input_layers: A NumPy array of shape (464, 517, 8) representing the input layers.
    Returns:
        A NumPy array of the same shape as the input, containing the normalized layers.
    """

    normalized_layers = np.zeros_like(fixed_input_layers, dtype=float)  # Important: Use float dtype

    for i in range(fixed_input_layers.shape[2]):  # Iterate through the 8 layers
        layer = fixed_input_layers[:, :, i]
        # Method 1: Min-Max Scaling (more common and generally recommended)
        min_val = np.min(layer)
        max_val = np.max(layer)

        if max_val - min_val == 0:  # Handle the case where min and max are equal to avoid division by zero
            normalized_layer = np.zeros_like(layer) # or np.full_like(layer, 0.5) or any other constant you prefer
        else:
            normalized_layer = (layer - min_val) / (max_val - min_val)

        # Method 2:  If you are sure you won't have any issues with min == max
        # normalized_layer = (layer - np.min(layer)) / (np.max(layer) - np.min(layer)) # Simpler, but potentially risky


        normalized_layers[:, :, i] = normalized_layer

    return normalized_layers

# Replace any -9999 values in the files with 0 for ignition and burned area files
def preprocess_layer(layer):
    layer[layer == -9999] = 0
    return layer

fixed_input_layers = preprocess_layer(fixed_input_layers)
fixed_input_layers = normalize_layers(fixed_input_layers)
# M=np.min(fixed_input_layers)
# N=np.max(fixed_input_layers)

# Model definition
def create_model():
    input_fixed = layers.Input(shape=(464, 516, 8))  # Fixed layers
    input_sparse = layers.Input(shape=(464, 516, 1))  # Sparse one-hot layer

    # Combine inputs
    x = layers.Concatenate()([input_fixed, input_sparse])

    # Convolutional feature extraction
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same', dilation_rate=10)(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same', dilation_rate=10)(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Upsampling to original size
    x = layers.Conv2DTranspose(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.UpSampling2D((2, 2))(x)
    x = layers.Conv2DTranspose(32, (3, 3), activation='relu', padding='same')(x)
    x = layers.UpSampling2D((2, 2))(x)

    # Final output layer
    output = layers.Conv2D(1, (1, 1), activation='linear')(x)

    # Model creation
    model = models.Model(inputs=[input_fixed, input_sparse], outputs=output)
    # model.summary()
    learning_rate = 0.00005  # You can change this value as needed
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss='mse' , metrics=['mae'])
    
    return model


# Prepare data for training
X_fixed = np.expand_dims(fixed_input_layers, axis=0)  # Expand for batch dimension
X_sparse = []
Y_output = []

for ignition_path, crown_fire_path in zip(ignition_files, crown_fire_files):
    # Load ignition point and burned area layers
    ignition_layer = tiff.imread(ignition_path)  # Shape: (464, 517)
    crown_fire_layer = tiff.imread(crown_fire_path)  # Shape: (464, 517)

    # Preprocess layers to replace -9999 with 0
    ignition_layer = preprocess_layer(ignition_layer)
    crown_fire_layer = preprocess_layer(crown_fire_layer)
    # crown_fire_layer = 10*crown_fire_layer

    # Ensure proper shape for model
    ignition_layer = np.expand_dims(ignition_layer, axis=-1)
    crown_fire_layer = np.expand_dims(crown_fire_layer, axis=-1)

    X_sparse.append(ignition_layer)
    Y_output.append(crown_fire_layer)

# Convert lists to numpy arrays
X_sparse = np.array(X_sparse)
Y_output = np.array(Y_output)

# Remove the last column to make it match with the CNN dimensions
X_sparse = X_sparse[:, :, :-1, :]  # Shape: (464, 516, 1)
Y_output = Y_output[:, :, :-1, :]  # Shape: (464, 516, 1)

# Replicate fixed input for all instances
X_fixed = np.tile(X_fixed, (len(X_sparse), 1, 1, 1))

# Shuffling the instances
indices = np.arange(len(X_fixed)) # Array of indices [0, 1, ..., 1216]
np.random.shuffle(indices) # Shuffle the indices in place
# Apply the shuffled indices to all arrays
X_fixed = X_fixed[indices]
X_sparse = X_sparse[indices]
Y_output = Y_output[indices]

# Create and train the model
model = create_model()
history = model.fit([X_fixed, X_sparse], Y_output, epochs=200, batch_size=8, validation_split=0.2)

# Save the trained model
model.save("Prediction_model.h5")



# Extract loss and validation loss to plot
loss = np.array(history.history['loss']) * 1e3
val_loss = np.array(history.history['val_loss']) * 1e3

# Extract mean absolute error (MAE) and validation MAE
mae = np.array(history.history['mae']) * 1e3
val_mae = np.array(history.history['val_mae']) * 1e3

epochs = range(1, len(loss) + 1)

# Plot Loss Curve
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(epochs, loss, 'bo-', label='Training Loss')
plt.plot(epochs, val_loss, 'r^-', label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss (MSE)')
plt.title('Training and Validation Loss')
plt.legend()

# Plot MAE Curve
plt.subplot(1, 2, 2)
plt.plot(epochs, mae, 'bo-', label='Training MAE')
plt.plot(epochs, val_mae, 'r^-', label='Validation MAE')
plt.xlabel('Epochs')
plt.ylabel('Mean Absolute Error (MAE)')
plt.title('Training and Validation MAE')
plt.legend()

plt.tight_layout()
plt.show()
