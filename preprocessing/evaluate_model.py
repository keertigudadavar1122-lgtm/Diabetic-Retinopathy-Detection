import os
import pandas as pd
import tensorflow as tf
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

# Load labels
df = pd.read_csv("preprocessing/processed_labels.csv")

# Split dataset (same 80:20 split)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
split_index = int(len(df) * 0.8)
test_df = df[split_index:]

# Prepare image paths and labels
image_folder = "preprocessing/processed_images"

test_paths = [
    os.path.join(image_folder, image_id + ".png")
    for image_id in test_df["id_code"]
]

test_labels = test_df["diagnosis"].to_numpy(dtype=np.int32)

# Load images
def load_image(image_path, label):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_png(image, channels=3)
    image = tf.image.convert_image_dtype(image, tf.float32)
    return image, label

test_dataset = tf.data.Dataset.from_tensor_slices(
    (test_paths, test_labels)
)

test_dataset = test_dataset.map(load_image)
test_dataset = test_dataset.batch(32)

# Load saved best model
model = tf.keras.models.load_model(
    "preprocessing/best_dr_model.keras"
)

# Evaluate model
loss, accuracy = model.evaluate(test_dataset)

print("Test Loss:", loss)
print("Test Accuracy:", accuracy * 100, "%")

# Generate predictions
predictions = model.predict(test_dataset)
predicted_labels = np.argmax(predictions, axis=1)

# Confusion matrix
cm = confusion_matrix(
    test_labels,
    predicted_labels,
    labels=[0, 1, 2, 3, 4]
)

print("\nConfusion Matrix:")
print(cm)

# Classification report
print("\nClassification Report:")
print(classification_report(
    test_labels,
    predicted_labels,
    labels=[0, 1, 2, 3, 4],
    target_names=[
        "No DR",
        "Mild",
        "Moderate",
        "Severe",
        "Proliferative DR"
    ],
    zero_division=0
))