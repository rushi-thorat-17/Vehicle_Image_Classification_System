import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load Trained Model
model = tf.keras.models.load_model("cnn_vehicle_model.h5")

# EXACT SAME ORDER AS TRAINING
class_names = [
    'auto rickshaw',
    'Bycycle',
    'Car',
    'cng',
    'Bike',
    'Taxi',
    'Truck'
]

# Page Config
st.set_page_config(
    page_title="Vehicle Classification",
    page_icon="🚗",
    layout="centered"
)

# Title
st.title("🚗 Vehicle Image Classification")

# Description
st.write("Upload a vehicle image for prediction")

# Upload Image
uploaded_file = st.file_uploader(
    "Choose Vehicle Image",
    type=["jpg", "jpeg", "png"]
)

# Prediction Block
if uploaded_file is not None:

    # Open Image
    image = Image.open(uploaded_file)

    # Display Image
    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    # Resize Image
    image = image.resize((128, 128))

    # Convert to RGB
    image = image.convert("RGB")

    # Convert to Array
    image_array = np.array(image)

    # Normalize
    image_array = image_array / 255.0

    # Expand Dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Prediction
    prediction = model.predict(image_array)

    # Highest Prediction Index
    predicted_index = np.argmax(prediction)

    # Prediction Label
    predicted_label = class_names[predicted_index]

    # Confidence
    confidence = prediction[0][predicted_index] * 100

    # Final Prediction
    st.success(f"Prediction : {predicted_label}")

    # Confidence Score
    st.info(f"Confidence : {confidence:.2f}%")

    # All Scores
    st.subheader("Prediction Scores")

    for i in range(len(class_names)):

        score = prediction[0][i] * 100

        st.write(f"{class_names[i]} : {score:.2f}%")