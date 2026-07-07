import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from sklearn.model_selection import train_test_split

from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical

# ===========================================
# SETTINGS
# ===========================================

CSV_FILE = "datasets/A_Z Handwritten Data.csv"
MODEL_PATH = "models/letter_model.keras"

# ===========================================
# LOAD MODEL
# ===========================================

print("=" * 50)
print("Loading Trained Model...")
print("=" * 50)

model = load_model(MODEL_PATH)

print("Model Loaded Successfully!\n")

# ===========================================
# LOAD DATASET
# ===========================================

print("Loading Dataset...\n")

data = pd.read_csv(CSV_FILE)

# First column = labels
y = data.iloc[:, 0].values

# Remaining columns = pixels
X = data.iloc[:, 1:].values

# Normalize
X = X.astype("float32") / 255.0

# Reshape into 28x28 grayscale images
X = X.reshape(-1, 28, 28, 1)

# One-hot encode labels
y_cat = to_categorical(y, 26)

# Split dataset (same as training)
_, X_test, _, y_test = train_test_split(
    X,
    y_cat,
    test_size=0.20,
    random_state=42,
    shuffle=True
)

print("Testing Images :", len(X_test))

# ===========================================
# PREDICT
# ===========================================

print("\nPredicting...\n")

predictions = model.predict(X_test, verbose=1)

predicted_labels = np.argmax(predictions, axis=1)
true_labels = np.argmax(y_test, axis=1)

# ===========================================
# ACCURACY
# ===========================================

accuracy = accuracy_score(true_labels, predicted_labels)

print("\n" + "=" * 50)
print(f"Test Accuracy : {accuracy * 100:.2f}%")
print("=" * 50)

# ===========================================
# CLASSIFICATION REPORT
# ===========================================

letters = [chr(i + 65) for i in range(26)]

print("\nClassification Report\n")

print(
    classification_report(
        true_labels,
        predicted_labels,
        target_names=letters
    )
)

# ===========================================
# CONFUSION MATRIX
# ===========================================

cm = confusion_matrix(
    true_labels,
    predicted_labels
)

plt.figure(figsize=(12, 12))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=letters
)

disp.plot(
    cmap="Blues",
    xticks_rotation=90
)

plt.title("Confusion Matrix")

plt.show()

# ===========================================
# RANDOM SAMPLE PREDICTIONS
# ===========================================

print("\nShowing Random Predictions...\n")

random_indices = np.random.choice(
    len(X_test),
    10,
    replace=False
)

plt.figure(figsize=(12, 6))

for i, idx in enumerate(random_indices):

    image = X_test[idx].reshape(28, 28)

    prediction = model.predict(
        X_test[idx].reshape(1, 28, 28, 1),
        verbose=0
    )[0]

    predicted = np.argmax(prediction)

    confidence = np.max(prediction)

    actual = true_labels[idx]

    plt.subplot(2, 5, i + 1)

    plt.imshow(image, cmap="gray")

    plt.title(
        f"A:{letters[actual]}\n"
        f"P:{letters[predicted]}\n"
        f"{confidence * 100:.1f}%"
    )

    plt.axis("off")

plt.tight_layout()

plt.show()

print("\nTesting Completed Successfully!")