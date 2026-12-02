import tensorflow as tf
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Load V3 model
model = tf.keras.models.load_model("mobilenet_dr_v3.keras")

# Load labels
df = pd.read_csv("preprocessing/processed_labels.csv")

# Same split used for previous model evaluation
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["diagnosis"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["diagnosis"]
)

# Load test images
X_test = []
y_test = []

for _, row in test_df.iterrows():
    image_path = "preprocessing/processed_images/" + row["id_code"] + ".png"

    image = tf.keras.utils.load_img(
        image_path,
        target_size=(224, 224)
    )

    image = tf.keras.utils.img_to_array(image)
    image = preprocess_input(image)

    X_test.append(image)
    y_test.append(row["diagnosis"])

X_test = np.array(X_test)
y_test = np.array(y_test)

# Evaluate model
loss, accuracy = model.evaluate(X_test, y_test, verbose=1)

print("\n========== MOBILENET V3 RESULTS ==========")
print("Test Accuracy:", round(accuracy * 100, 2), "%")
print("Test Loss:", round(loss, 4))

# Predictions
predictions = model.predict(X_test)
y_pred = np.argmax(predictions, axis=1)

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification report
class_names = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        zero_division=0
    )
)