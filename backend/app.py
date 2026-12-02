from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import os
import cv2
from PIL import Image

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "mobilenet_dr_v2.keras")
model = tf.keras.models.load_model(MODEL_PATH)

base_model = model.get_layer("mobilenetv2_1.00_224")

print("MobileNetV2 model loaded successfully!")
print("Grad-CAM base model:", base_model.name)
print("Grad-CAM layer:", base_model.get_layer("out_relu").name)

class_names = [
    "No Diabetic Retinopathy",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative Diabetic Retinopathy"
]


def make_gradcam_heatmap(img_array):

    inputs = base_model.input
    conv_outputs = base_model.get_layer("out_relu").output

    x = base_model.output
    x = model.layers[1](x)
    x = model.layers[2](x)
    predictions = model.layers[3](x)

    grad_model = tf.keras.models.Model(
        inputs=inputs,
        outputs=[conv_outputs, predictions]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)

        predicted_class = tf.argmax(predictions[0])
        loss = predictions[:, predicted_class]

    grads = tape.gradient(loss, conv_outputs)

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (
        tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    )

    return heatmap.numpy()


@app.route("/", methods=["GET", "POST"])
def home():

    if request.method == "POST":

        file = request.files.get("image")

        if file is None or file.filename == "":
            return render_template("index.html")

        image = Image.open(file).convert("RGB")

        # Save original uploaded image
        image.save(
            os.path.join(app.static_folder, "uploaded_image.png")
        )

        # Resize image for MobileNetV2
        image = image.resize((224, 224))

        img_array = np.array(image).astype(np.float32)
        img_array = preprocess_input(img_array)
        img_array = np.expand_dims(img_array, axis=0)

        # Predict diabetic retinopathy class
        prediction = model.predict(img_array)

        print("All class probabilities:", prediction[0])
        predicted_class = int(np.argmax(prediction[0]))
        confidence = float(np.max(prediction[0]) * 100)

        # Generate Grad-CAM heatmap
        heatmap = make_gradcam_heatmap(img_array)

        heatmap = cv2.resize(heatmap, (224, 224))
        heatmap = np.uint8(255 * heatmap)

        heatmap = cv2.applyColorMap(
            heatmap,
            cv2.COLORMAP_JET
        )

        original_image = cv2.cvtColor(
            np.array(image),
            cv2.COLOR_RGB2BGR
        )

        overlay = cv2.addWeighted(
            original_image,
            0.6,
            heatmap,
            0.4,
            0
        )

        cv2.imwrite(
            os.path.join(app.static_folder, "gradcam_overlay.png"),
            overlay
        )

        print("Predicted class:", class_names[predicted_class])
        print("Confidence:", round(confidence, 2))

        return render_template(
            "index.html",
            prediction=class_names[predicted_class],
            confidence=round(confidence, 2)
        )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)