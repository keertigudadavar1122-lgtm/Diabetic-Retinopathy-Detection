import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


# 1. Dataset paths
csv_path = "preprocessing/processed_labels.csv"
image_folder = "preprocessing/processed_images"

df = pd.read_csv(csv_path)

# 2. Split dataset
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


# 3. Load and preprocess images
def load_image(image_id, label):

    image_path = tf.strings.join([
        image_folder, "/", image_id, ".png"
    ])

    image = tf.io.read_file(image_path)
    image = tf.image.decode_png(image, channels=3)
    image = tf.image.resize(image, (224, 224))
    image = preprocess_input(image)

    return image, tf.cast(label, tf.int32)


# 4. Create datasets
def create_dataset(dataframe, training=False):

    dataset = tf.data.Dataset.from_tensor_slices(
        (
            dataframe["id_code"].values,
            dataframe["diagnosis"].values
        )
    )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if training:
        dataset = dataset.shuffle(
            1000,
            reshuffle_each_iteration=True
        )

    dataset = dataset.batch(32)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


train_dataset = create_dataset(train_df, training=True)
val_dataset = create_dataset(val_df)
test_dataset = create_dataset(test_df)

print("Datasets created successfully!")


# 5. Calculate class weights
classes = np.array([0, 1, 2, 3, 4])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_df["diagnosis"].values
)

class_weights = dict(zip(classes, weights))

print("Class weights:", class_weights)


# 6. Create MobileNetV2 base model
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False


# 7. Data augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomContrast(0.10)
])


# 8. Build complete model
inputs = tf.keras.Input(shape=(224, 224, 3))

x = data_augmentation(inputs)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.4)(x)

outputs = tf.keras.layers.Dense(
    5,
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

model.summary()


# 9. Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# 10. Callbacks
callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=0.000001
    )
]


# 11. Initial training
print("\n========== INITIAL TRAINING ==========")

history1 = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=8,
    class_weight=class_weights,
    callbacks=callbacks
)

initial_val_loss = min(history1.history["val_loss"])

model.save("mobilenet_v3_stage1.keras")

print("Initial training completed!")


# 12. Fine-tuning
print("\n========== FINE-TUNING ==========")

base_model.trainable = True

# Unfreeze only the last 30 layers.
# Keep Batch Normalization layers frozen.
for layer in base_model.layers[:-30]:
    layer.trainable = False

for layer in base_model.layers[-30:]:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history2 = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=8,
    class_weight=class_weights,
    callbacks=callbacks
)

fine_tune_val_loss = min(history2.history["val_loss"])

model.save("mobilenet_v3_stage2.keras")

print("Fine-tuning completed!")


# 13. Select the model with better validation loss
if fine_tune_val_loss < initial_val_loss:
    print("Fine-tuned model selected!")
    best_model = tf.keras.models.load_model(
        "mobilenet_v3_stage2.keras"
    )
else:
    print("Initial model selected!")
    best_model = tf.keras.models.load_model(
        "mobilenet_v3_stage1.keras"
    )

best_model.save("mobilenet_dr_v3.keras")

print("\nBest MobileNetV2 V3 model saved successfully!")
print("Selected validation loss:", min(
    initial_val_loss, fine_tune_val_loss
))

print("\nTraining completed successfully!")