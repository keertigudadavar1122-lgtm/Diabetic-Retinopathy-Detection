import tensorflow as tf
import numpy as np
import cv2

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Load the trained model
model = tf.keras.models.load_model("mobilenet_dr_model.keras")

# Select a retinal image
image_id = "0083ee8054ee"

image_path = f"preprocessing/processed_images/{image_id}.png"

# Load the image
image = cv2.imread(image_path)

if image is None:
    print("Image not found. Check the image ID.")
else:
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (224, 224))

    # Preprocess the image
    image = preprocess_input(image.astype(np.float32))
    image = np.expand_dims(image, axis=0)

    # Predict the class
    prediction = model.predict(image)

    predicted_class = np.argmax(prediction[0])
    confidence = np.max(prediction[0]) * 100

    print("Predicted Class:", predicted_class)
    print("Confidence:", round(confidence, 2), "%")