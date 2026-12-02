Diabetic Retinopathy Detection Using CNN, MobileNetV2 and Grad-CAM

Project Overview

This project focuses on detecting and classifying Diabetic Retinopathy (DR) from retinal fundus images using Deep Learning.

It uses CNN and MobileNetV2 models to classify retinal images into five stages of diabetic retinopathy. Grad-CAM is used to generate visual heatmaps that help explain the model's predictions.

DR Classification

The system identifies five classes:

- Class 0 – No Diabetic Retinopathy
- Class 1 – Mild
- Class 2 – Moderate
- Class 3 – Severe
- Class 4 – Proliferative Diabetic Retinopathy

Technologies Used

- Python
- TensorFlow and Keras
- CNN
- MobileNetV2
- OpenCV
- Flask
- NumPy and Pandas
- Matplotlib
- Grad-CAM

Features

- Retinal image upload
- Five-class DR classification
- Prediction confidence percentage
- Grad-CAM heatmap visualization
- Flask-based web application
- Model performance comparison

Dataset

The project uses the APTOS 2019 Blindness Detection dataset.

The dataset is not included in this repository.

Model Results

Model| Test Accuracy
CNN| 69.71%
MobileNetV2 V2| 69.45%
MobileNetV2 V3| 54.36%

These are experimental results from the current project implementation.

How to Run

1. Install the required Python libraries:
   
   "pip install -r requirements.txt"

2. Place the dataset and required trained model files in their expected project locations.

3. Start the Flask application:
   
   "python backend/app.py"

4. Open "http://127.0.0.1:5000" in your browser.

Disclaimer

This project is developed for academic and educational purposes. It is not intended to replace professional medical diagnosis.
