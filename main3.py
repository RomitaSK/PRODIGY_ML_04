import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# ===============================
# 1. CONFIGURATION & PATHS
# ===============================
# Path where the kaggle dataset is extracted
DATASET_PATH = "leapGestRecog"
IMG_SIZE = 64  # Resizing to 64x64 for better feature extraction
SUBJECTS = ["00", "01", "02"]  # Using a subset for speed; remove limits for full training
EPOCHS = 10
BATCH_SIZE = 32


# ===============================
# 2. DATA LOADING & PREPROCESSING
# ===============================
def load_data():
    data = []
    labels = []
    # Mapping gesture folder names to integers
    label_map = {
        '01_palm': 0, '02_l': 1, '03_fist': 2, '04_fist_moved': 3,
        '05_thumb': 4, '06_index': 5, '07_ok': 6, '08_palm_moved': 7,
        '09_c': 8, '10_down': 9
    }

    print("Starting data loading...")

    # Iterate through subject folders (00, 01, etc.)
    for subject in os.listdir(DATASET_PATH):
        if subject not in SUBJECTS: continue

        sub_path = os.path.join(DATASET_PATH, subject)
        if not os.path.isdir(sub_path): continue

        for gesture_name in os.listdir(sub_path):
            gesture_path = os.path.join(sub_path, gesture_name)
            if gesture_name not in label_map: continue

            for img_name in os.listdir(gesture_path):
                img_path = os.path.join(gesture_path, img_name)

                # Read as Grayscale to simplify the model
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None: continue

                # Resize and normalize
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                data.append(img)
                labels.append(label_map[gesture_name])

    return np.array(data), np.array(labels), label_map


X, y, label_names = load_data()

# Reshape for CNN (Samples, Height, Width, Channels)
X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1)
X = X.astype('float32') / 255.0  # Normalization

# One-hot encode labels
y = to_categorical(y, num_classes=10)

# Split into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

print(f"Data Loaded. Training: {X_train.shape[0]}, Testing: {X_test.shape[0]}")

# ===============================
# 3. CNN MODEL ARCHITECTURE
# ===============================

model = Sequential([
    # First Convolutional Block
    Conv2D(32, (3, 3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    MaxPooling2D((2, 2)),

    # Second Convolutional Block
    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),

    # Third Convolutional Block
    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),

    # Fully Connected Layers
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),  # Prevents overfitting
    Dense(10, activation="softmax")  # 10 output classes
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ===============================
# 4. TRAINING
# ===============================
print("\nStarting Training...")
history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test, y_test),
    verbose=1
)

# ===============================
# 5. EVALUATION & VISUALIZATION
# ===============================
score = model.evaluate(X_test, y_test, verbose=0)
print(f"\nFinal Test Accuracy: {score[1] * 100:.2f}%")

# Save the trained model
model.save("hand_gesture_recognition_model.h5")
print("Model saved as 'hand_gesture_recognition_model.h5'")

# Plot Training History
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Accuracy over Epochs')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss over Epochs')
plt.legend()

plt.show()