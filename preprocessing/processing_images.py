import cv2
import os
import pandas as pd

# Dataset folder
image_folder = "aptos2019-blindness-detection/train_images"

# Read image names
images = os.listdir(image_folder)

print("Total images:", len(images))

# Select first image
image_path = os.path.join(image_folder, images[0])

# Read retinal image
img = cv2.imread(image_path)

if img is not None:
    print("Image loaded successfully")
    print("Original image shape:", img.shape)
else:
    print("Image could not be loaded")
# Resize image for display
resized_img = cv2.resize(img, (600, 400))

# Display resized image
cv2.imshow("Retinal Image", resized_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
# Image preprocessing

# Resize image for AI model
processed_img = cv2.resize(img, (224, 224))

# Improve image quality using Gaussian Blur
processed_img = cv2.GaussianBlur(processed_img, (5, 5), 0)

print("Image preprocessing completed")
print("Processed image shape:", processed_img.shape)
# Normalize image
normalized_img = processed_img / 255.0

print("Image normalization completed")
# Save processed image
# Save processed image
cv2.imwrite("preprocessing/processed_images/processed_retina.jpg", processed_img)

print("Processed image saved successfully")
# Load training labels
df = pd.read_csv("aptos2019-blindness-detection/train.csv")

print("Training dataset loaded successfully")
print(df.head())
# Count images in each category
print("Images in each diagnosis category:")
print(df["diagnosis"].value_counts().sort_index())