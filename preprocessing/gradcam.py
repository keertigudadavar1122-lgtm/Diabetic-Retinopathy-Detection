import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import cv2
import pandas as pd

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
# Load trained MobileNetV2 model
model = tf.keras.models.load_model("../mobilenet_dr_model.keras")

print("MobileNetV2 model loaded successfully!")

# Access MobileNetV2 base model
base_model = model.layers[0]

print("Base model:", base_model.name)

# Check Grad-CAM convolutional layer
print("Grad-CAM layer:", base_model.get_layer("out_relu").name)
def make_gradcam_heatmap(img_array, model, base_model):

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
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (
        tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    )

    return heatmap.numpy(), int(predicted_class.numpy())
    # Load one test image
image_id = "000c1434d8d7"
image_path = f"processed_images/{image_id}.png"
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

original_image = cv2.resize(image, (224, 224))

img_array = preprocess_input(
    original_image.astype(np.float32)
)

img_array = np.expand_dims(img_array, axis=0)

print("Retinal image loaded successfully!")
print("Image shape:", img_array.shape)
# Generate Grad-CAM heatmap
heatmap, predicted_class = make_gradcam_heatmap(
    img_array,
    model,
    base_model
)

print("Predicted class:", predicted_class)
print("Grad-CAM heatmap generated successfully!")
# Display Grad-CAM heatmap
plt.imshow(heatmap, cmap="jet")
plt.colorbar()
plt.title("Grad-CAM Heatmap")
plt.show()
# Overlay heatmap on original retinal image
heatmap_resized = cv2.resize(heatmap, (224, 224))

heatmap_uint8 = np.uint8(255 * heatmap_resized)

heatmap_color = cv2.applyColorMap(
    heatmap_uint8, cv2.COLORMAP_JET
)

heatmap_color = cv2.cvtColor(
    heatmap_color, cv2.COLOR_BGR2RGB
)

superimposed_image = cv2.addWeighted(
    original_image, 0.6, heatmap_color, 0.4, 0
)

plt.figure(figsize=(8, 8))
plt.imshow(superimposed_image)
plt.title("Grad-CAM Overlay")
plt.axis("off")
plt.savefig("gradcam_overlay.png")
plt.show()