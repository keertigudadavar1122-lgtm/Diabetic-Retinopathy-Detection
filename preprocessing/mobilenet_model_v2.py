import tensorflow as tf
import numpy as np
import pandas as pd

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Load NEW MobileNetV2 V2 model
model = tf.keras.models.load_model("mobilenet_dr_v2.keras")

print("New MobileNetV2 V2 model loaded successfully!")

# Dataset paths
csv_path = "preprocessing/processed_labels.csv"
image_folder = "preprocessing/processed_images"

# Load dataset
df = pd.read_csv(csv_path)

# Split dataset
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

print("Testing images:", len(test_df))


# Load and preprocess images
def load_image(image_id, label):

    image_path = tf.strings.join([
        image_folder, "/", image_id, ".png"
    ])

    image = tf.io.read_file(image_path)
    image = tf.image.decode_png(image, channels=3)
    image = tf.image.resize(image, (224, 224))
    image = preprocess_input(image)

    return image, label


# Create testing dataset
test_dataset = tf.data.Dataset.from_tensor_slices(
    (
        test_df["id_code"].values,
        test_df["diagnosis"].values
    )
)

test_dataset = test_dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_dataset = test_dataset.batch(32).prefetch(
    tf.data.AUTOTUNE
)

print("Testing dataset created successfully!")


# Evaluate model
test_loss, test_accuracy = model.evaluate(test_dataset)

print("\n========== TEST RESULTS ==========")
print("MobileNetV2 V2 Test Accuracy:", test_accuracy * 100, "%")
print("MobileNetV2 V2 Test Loss:", test_loss)


# Generate predictions
y_true = []
y_pred = []

for images, labels in test_dataset:
    predictions = model.predict(images, verbose=0)

    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(predictions, axis=1))


# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

print("\n========== CONFUSION MATRIX ==========")
print(cm)


# Classification report
print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3, 4],
        target_names=[
            "No DR",
            "Mild",
            "Moderate",
            "Severe",
            "Proliferative DR"
        ],
        zero_division=0
    )
)

print("\nEvaluation completed successfully!")