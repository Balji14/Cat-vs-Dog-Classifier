import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ------------------ Load Model ------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("model_catdog.h5")
    return model

model = load_model()

# ------------------ Image Settings ------------------
IMG_SIZE = (128, 128)

# IMPORTANT: check your class indices from training
# Example: {'cat': 0, 'dog': 1}
class_names = {0: "Cat", 1: "Dog"}

# ------------------ Streamlit UI ------------------
st.title("🐶🐱 Cat vs Dog Classifier")
st.write("Upload an image and the model will predict whether it is a Cat or Dog.")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    img = image.convert("RGB")
    img = img.resize(IMG_SIZE)
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    pred = model.predict(img_array)
    pred_class = np.argmax(pred, axis=1)[0]
    confidence = np.max(pred) * 100

    st.subheader("Prediction Result:")
    st.success(f"✅ Predicted: {class_names[pred_class]}")
    st.info(f"Confidence: {confidence:.2f}%")
    