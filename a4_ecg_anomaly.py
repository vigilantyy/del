# a. Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import MeanSquaredLogarithmicError
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report

# Check versions
print("TensorFlow version:", tf.__version__)
print("Keras version:", keras.__version__)
print("NumPy version:", np.__version__)
print("Pandas version:", pd.__version__)

# b. Upload / access the dataset and preparation
url = "http://storage.googleapis.com/download.tensorflow.org/data/ecg.csv"
df = pd.read_csv(url)
print("Dataset loaded successfully!")
print("Shape:", df.shape)

df.head()
df.info()

print("Missing values:")
print(df.isnull().sum().sum())

# Check target/classes
print(df.iloc[:, -1].value_counts())

# Separate X and y
X = df.iloc[:, :-1]
y = df.iloc[:, -1]
print("Features shape:", X.shape)
print("Target shape:", y.shape)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

print("Training class distribution:")
print(y_train.value_counts())

# Filter normal training samples (Label 1.0 = Normal ECG)
X_train_normal = X_train[y_train == 1]
print("Normal training samples:", X_train_normal.shape)

# Scale the Data
scaler = MinMaxScaler()
X_train_normal_scaled = scaler.fit_transform(X_train_normal)
X_test_scaled = scaler.transform(X_test)

print("Minimum value:", X_train_normal_scaled.min())
print("Maximum value:", X_train_normal_scaled.max())

# Define Input Dimension
input_dim = X_train_normal_scaled.shape[1]
print("Input dimension:", input_dim)

# c. Encoder converts it into latent representation
encoder = Sequential([
    Dense(128, activation="relu", input_shape=(input_dim,)),
    Dense(64, activation="relu"),
    Dense(32, activation="relu"),
    Dense(16, activation="relu")
], name="Encoder")
encoder.summary()

# d. Decoder networks convert it back to the original input
decoder = Sequential([
    Dense(32, activation="relu", input_shape=(16,)),
    Dense(64, activation="relu"),
    Dense(128, activation="relu"),
    Dense(input_dim, activation="sigmoid")
], name="Decoder")
decoder.summary()

# e. Compile the models with Optimizer, Loss, and Evaluation Metrics
autoencoder = Sequential([
    encoder,
    decoder
], name="ECG_Autoencoder")
autoencoder.summary()

autoencoder.compile(
    optimizer=Adam(),
    loss=MeanSquaredLogarithmicError(),
    metrics=["mse"]
)

# Train the Autoencoder (Note: x and y args were cut off in PDF margin)
history = autoencoder.fit(
    X_train_normal_scaled,
    X_train_normal_scaled,
    epochs=20,
    batch_size=512,
    validation_split=0.2,
    shuffle=True,
    verbose=1
)

print(history.history.keys())

# Plot Training Loss
plt.figure(figsize=(10, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("MSLE Loss")
plt.title("Autoencoder Training and Validation Loss")
plt.legend()
plt.grid()
plt.show()

# Plot MSE
plt.figure(figsize=(10, 5))
plt.plot(history.history["mse"], label="Training MSE")
plt.plot(history.history["val_mse"], label="Validation MSE")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("Autoencoder MSE")
plt.legend()
plt.grid()
plt.show()

# Reconstruct Test Data
reconstructed = autoencoder.predict(X_test_scaled)
print("Original shape:", X_test_scaled.shape)
print("Reconstructed shape:", reconstructed.shape)

# Calculate Reconstruction Errors
reconstruction_errors = tf.keras.losses.msle(X_test_scaled, reconstructed)
reconstruction_errors = reconstruction_errors.numpy()
print("Number of reconstruction errors:", len(reconstruction_errors))

print("Minimum reconstruction error:", reconstruction_errors.min())
print("Maximum reconstruction error:", reconstruction_errors.max())
print("Mean reconstruction error:", reconstruction_errors.mean())

# Set Anomaly Threshold & Plot Distribution
threshold = np.mean(reconstruction_errors) + np.std(reconstruction_errors)
print("Anomaly Threshold:", threshold)

plt.figure(figsize=(10, 5))
plt.hist(reconstruction_errors, bins=50)
plt.axvline(threshold, linestyle="--", label="Anomaly Threshold")
plt.xlabel("Reconstruction Error")
plt.ylabel("Number of Samples")
plt.title("Distribution of ECG Reconstruction Errors")
plt.legend()
plt.grid()
plt.show()

# Predict Classes & Evaluate
predictions = np.where(reconstruction_errors > threshold, 0, 1)
print("Predicted classes:")
print(predictions[:20])

print(classification_report(y_test, predictions))

# Plot ECG Anomaly Scores
plt.figure(figsize=(12, 5))
plt.plot(reconstruction_errors, label="Reconstruction Error")
plt.axhline(threshold, linestyle="--", label="Anomaly Threshold")
plt.xlabel("ECG Sample")
plt.ylabel("Anomaly Score")
plt.title("ECG Anomaly Scores")
plt.legend()
plt.grid()
plt.show()