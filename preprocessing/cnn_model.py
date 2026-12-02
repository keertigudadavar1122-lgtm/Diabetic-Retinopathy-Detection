import os
import pandas as pd
import tensorflow as tf
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt

# Load the dataset labels
df = pd.read_csv("preprocessing/processed_labels.csv")

# Shuffle the dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Split dataset: 80% training and 20% testing
split_index = int(len(df) * 0.8)

train_df = df[:split_index]
test_df = df[split_index:]

print("Dataset loaded successfully")
print("Total images:", len(df))
print("Training images:", len(train_df))
print("Testing images:", len(test_df))
# Prepare image paths
image_folder = "preprocessing/processed_images"

train_paths = [
    os.path.join(image_folder, image_id + ".png")
    for image_id in train_df["id_code"]
]

test_paths = [
    os.path.join(image_folder, image_id + ".png")
    for image_id in test_df["id_code"]
]

# Get diagnosis labels
train_labels = train_df["diagnosis"].to_numpy(dtype=np.int32)
test_labels = test_df["diagnosis"].to_numpy(dtype=np.int32)

print("Image paths prepared successfully")
print("Training labels:", len(train_labels))
print("Testing labels:", len(test_labels))
# Function to load and preprocess images
def load_image(image_path, label):

    image = tf.io.read_file(image_path)

    image = tf.image.decode_png(image, channels=3)

    # Normalize pixel values between 0 and 1
    image = tf.image.convert_image_dtype(image, tf.float32)

    return image, label


# Create training dataset
train_dataset = tf.data.Dataset.from_tensor_slices(
    (train_paths, train_labels)
)

train_dataset = train_dataset.map(
    load_image, num_parallel_calls=tf.data.AUTOTUNE
)

train_dataset = train_dataset.shuffle(500).batch(32).prefetch(
    tf.data.AUTOTUNE
)


# Create testing dataset
test_dataset = tf.data.Dataset.from_tensor_slices(
    (test_paths, test_labels)
)

test_dataset = test_dataset.map(
    load_image, num_parallel_calls=tf.data.AUTOTUNE
)

test_dataset = test_dataset.batch(32).prefetch(
    tf.data.AUTOTUNE
)

print("Training and testing datasets prepared successfully")
# Check one batch of images
for images, labels in train_dataset.take(1):

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Minimum pixel value:", tf.reduce_min(images).numpy())
    print("Maximum pixel value:", tf.reduce_max(images).numpy())

print("Image loading test completed")
# Data augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1)
])
# Build CNN model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(224, 224, 3)),
    data_augmentation,

    tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(5, activation='softmax')
])

print("CNN model created successfully")
model.summary()
# Compile the CNN model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("CNN model compiled successfully")
# Calculate class weights
class_counts = np.bincount(train_labels, minlength=5)
print("Images in each class:", class_counts)
print("Class labels: 0=No DR, 1=Mild, 2=Moderate, 3=Severe, 4=Proliferative DR")

class_weights = {
    i: len(train_labels) / (5 * count)
    for i, count in enumerate(class_counts)
    if count > 0
}

print("Class weights calculated:", class_weights)
# Save the best model
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "preprocessing/best_dr_model.keras",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max"
)
# Train the CNN model
history = model.fit(
    train_dataset,
    epochs=10,
    validation_data=test_dataset,
    class_weight=class_weights,
    callbacks=[checkpoint]
)

print("CNN model training completed")
# Save the trained model
model.save("preprocessing/dr_model.keras")

print("Trained model saved successfully")
# Evaluate model predictions
predictions = model.predict(test_dataset)

predicted_labels = np.argmax(predictions, axis=1)

# Generate confusion matrix
cm = confusion_matrix(
    test_labels,
    predicted_labels,
    labels=[0, 1, 2, 3, 4]
)

print("Confusion Matrix:")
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

# Display confusion matrix
plt.figure(figsize=(8, 6))
plt.imshow(cm, cmap="Blues")
plt.title("Diabetic Retinopathy Confusion Matrix")
plt.xlabel("Predicted Diagnosis")
plt.ylabel("Actual Diagnosis")
plt.xticks(range(5), ["0", "1", "2", "3", "4"])
plt.yticks(range(5), ["0", "1", "2", "3", "4"])
plt.colorbar()

for i in range(5):
    for j in range(5):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()
plt.show()