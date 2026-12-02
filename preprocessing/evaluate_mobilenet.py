import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

# Load saved MobileNetV2 model
model = tf.keras.models.load_model("mobilenet_dr_v2.keras")

print("MobileNetV2 model loaded successfully!")
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Dataset path
csv_path = "preprocessing/processed_labels.csv"
image_folder = "preprocessing/processed_images"

# Load dataset
df = pd.read_csv(csv_path)

# Split dataset (same random state and stratification)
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
# Evaluate model on testing dataset
test_loss, test_accuracy = model.evaluate(test_dataset)

print("MobileNetV2 Test Accuracy:", test_accuracy * 100, "%")
print("MobileNetV2 Test Loss:", test_loss)
# Generate predictions
y_true = []
y_pred = []

for images, labels in test_dataset:
    predictions = model.predict(images, verbose=0)

    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(predictions, axis=1))

print("Predictions generated successfully!")
# Generate confusion matrix
cm = confusion_matrix(y_true, y_pred)

print("Confusion Matrix:")
print(cm)
print("Classification Report:")

report = classification_report(
    y_true,
    y_pred,
    zero_division=0
)

print(report)
