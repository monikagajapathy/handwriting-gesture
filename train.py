import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)
from tensorflow.keras.utils import to_categorical

# =====================================================
# SETTINGS
# =====================================================

CSV_FILE = "datasets/A_Z Handwritten Data.csv"

MODEL_FOLDER = "models"

MODEL_NAME = "letter_model.keras"

IMAGE_SIZE = 28

EPOCHS = 1

BATCH_SIZE = 64

# =====================================================
# CREATE MODEL DIRECTORY
# =====================================================

os.makedirs(MODEL_FOLDER, exist_ok=True)

# =====================================================
# LOAD CSV
# =====================================================

print("=" * 50)
print("Loading Dataset...")
print("=" * 50)

data = pd.read_csv(CSV_FILE)

print("Dataset Loaded Successfully!\n")

print(data.head())

# =====================================================
# SPLIT LABELS & PIXELS
# =====================================================

X = data.iloc[:, 1:].values

y = data.iloc[:, 0].values

print("\nTotal Samples :", len(X))

print("Image Shape Before :", X.shape)

# =====================================================
# NORMALIZE
# =====================================================

X = X.astype("float32") / 255.0

# =====================================================
# RESHAPE
# =====================================================

X = X.reshape(-1, 28, 28, 1)

print("Image Shape After :", X.shape)

# =====================================================
# ONE HOT ENCODING
# =====================================================

y = to_categorical(y, 26)

print("Labels Shape :", y.shape)

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    shuffle=True

)

print("\nTraining Samples :", len(X_train))

print("Testing Samples :", len(X_test))

# =====================================================
# SHOW SAMPLE IMAGES
# =====================================================

letters = [chr(i + 65) for i in range(26)]

plt.figure(figsize=(12,5))

for i in range(10):

    plt.subplot(2,5,i+1)

    plt.imshow(X_train[i].reshape(28,28), cmap="gray")

    label = np.argmax(y_train[i])

    plt.title(letters[label])

    plt.axis("off")

plt.tight_layout()

plt.show()

# =====================================================
# BUILD CNN
# =====================================================

print("\nBuilding CNN...\n")

model = Sequential()

model.add(

    Conv2D(

        32,

        (3,3),

        activation="relu",

        input_shape=(28,28,1)

    )

)

model.add(MaxPooling2D(2,2))

model.add(

    Conv2D(

        64,

        (3,3),

        activation="relu"

    )

)

model.add(MaxPooling2D(2,2))

model.add(

    Conv2D(

        128,

        (3,3),

        activation="relu"

    )

)

model.add(MaxPooling2D(2,2))

model.add(Flatten())

model.add(Dense(256, activation="relu"))

model.add(Dropout(0.5))

model.add(Dense(26, activation="softmax"))

# =====================================================
# COMPILE
# =====================================================

model.compile(

    optimizer="adam",

    loss="categorical_crossentropy",

    metrics=["accuracy"]

)

model.summary()

# =====================================================
# TRAIN
# =====================================================

print("\nTraining Started...\n")

history = model.fit(

    X_train,

    y_train,

    validation_data=(X_test, y_test),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    verbose=1

)

# =====================================================
# SAVE MODEL
# =====================================================

model.save(os.path.join(MODEL_FOLDER, MODEL_NAME))

print("\nModel Saved Successfully!")

# =====================================================
# SAVE LABELS
# =====================================================

with open(os.path.join(MODEL_FOLDER, "labels.txt"), "w") as file:

    for i in range(26):

        file.write(chr(i+65) + "\n")

print("Labels Saved!")

# =====================================================
# EVALUATE
# =====================================================

loss, accuracy = model.evaluate(

    X_test,

    y_test,

    verbose=0

)

print("\nFinal Accuracy :", round(accuracy*100,2), "%")

# =====================================================
# ACCURACY GRAPH
# =====================================================

plt.figure(figsize=(10,5))

plt.plot(history.history["accuracy"])

plt.plot(history.history["val_accuracy"])

plt.title("Training Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend(["Train","Validation"])

plt.grid()

plt.show()

# =====================================================
# LOSS GRAPH
# =====================================================

plt.figure(figsize=(10,5))

plt.plot(history.history["loss"])

plt.plot(history.history["val_loss"])

plt.title("Training Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend(["Train","Validation"])

plt.grid()

plt.show()

print("\nTraining Completed Successfully!")
