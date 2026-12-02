import os
import pandas as pd
import numpy as np
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Load dataset labels
df = pd.read_csv("preprocessing/processed_labels.csv")

# Split into training (70%), validation (15%) and testing (15%)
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

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))

print("Training class counts:")
print(train_df["diagnosis"].value_counts().sort_index())
# Image folder
image_folder = "preprocessing/processed_images"

# Function to load and preprocess images
def load_image(image_id, label):

    image_path = tf.strings.join([
        image_folder, "/", image_id, ".png"
    ])

    image = tf.io.read_file(image_path)
    image = tf.image.decode_png(image, channels=3)
    image = tf.image.resize(image, (224, 224))

    image = preprocess_input(image)

    return image, label
    # Create training dataset
train_dataset = tf.data.Dataset.from_tensor_slices(
    (
        train_df["id_code"].values,
        train_df["diagnosis"].values
    )
)

train_dataset = train_dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

train_dataset = train_dataset.shuffle(500).batch(32).prefetch(
    tf.data.AUTOTUNE
)


# Create validation dataset
val_dataset = tf.data.Dataset.from_tensor_slices(
    (
        val_df["id_code"].values,
        val_df["diagnosis"].values
    )
)

val_dataset = val_dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

val_dataset = val_dataset.batch(32).prefetch(
    tf.data.AUTOTUNE
)

print("MobileNetV2 datasets prepared successfully")
# Check one batch of images
for images, labels in train_dataset.take(1):

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)

print("MobileNetV2 image loading test completed")
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(5, activation="softmax")
])

model.summary()
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_df["diagnosis"]),
    y=train_df["diagnosis"]
)

class_weights = dict(enumerate(class_weights))

print("Class weights:", class_weights)
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=10,
    class_weight=class_weights
)
model.save("mobilenet_dr_improved.keras")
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

print("Testing dataset prepared successfully")

print("MobileNetV2 model saved successfully!")