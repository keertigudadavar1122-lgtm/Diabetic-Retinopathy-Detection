import os
import cv2
import pandas as pd
# Dataset paths
image_folder = "aptos2019-blindness-detection/train_images"
csv_file = "aptos2019-blindness-detection/train.csv"
# Load training labels
df = pd.read_csv(csv_file)

print("Dataset loaded successfully")
print("Total training images:", len(df))
# Create lists for images and labels
images = []
labels = []

print("Image and label lists created")
# Connect images with their labels
for index, row in df.iterrows():

    image_name = row["id_code"] + ".png"
    image_path = os.path.join(image_folder, image_name)

    if os.path.exists(image_path):
        images.append(image_path)
        labels.append(row["diagnosis"])

print("Images and labels connected successfully")
print("Total images found:", len(images))
print("Total labels found:", len(labels))
output_folder = "preprocessing/processed_images"
os.makedirs(output_folder, exist_ok=True)
# Resize all training images
processed_images = []

for image_path in images:
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))
    processed_images.append(img)

print("All training images resized successfully")
print("Total processed images:", len(processed_images))
# Save all processed images
for image_path, img in zip(images, processed_images):
    image_name = os.path.basename(image_path)
    save_path = os.path.join(output_folder, image_name)
    cv2.imwrite(save_path, img)

print("All processed images saved successfully")
# Normalize all images
normalized_images = []

for img in processed_images:
    normalized_img = img / 255.0
    normalized_images.append(normalized_img)

print("All images normalized successfully")
print("Total normalized images:", len(normalized_images))
# Save image labels
df[["id_code", "diagnosis"]].to_csv(
    "preprocessing/processed_labels.csv", index=False
)

print("Image labels saved successfully")

