import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page Configuration
st.set_page_config(
    page_title="Cat vs Dog Classifier",
    page_icon="🐱🐶",
    layout="centered"
)

# Application Header
st.title("🐾 Cat vs Dog Classifier")
st.write("Upload an image and the model will predict whether it is a Cat or a Dog.")

# Load Model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model_catdog.h5")

with st.spinner("Loading AI model..."):
    model = load_model()

IMG_SIZE = (128, 128)
class_names = {0: "Cat", 1: "Dog"}

# File Uploader Container
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

# Display Results
if uploaded_file is not None:
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Uploaded Image")
        image = Image.open(uploaded_file)
        st.image(image, use_container_width=True)
        
    with col2:
        st.subheader("Result")
        with st.spinner("Analyzing image..."):
            # Preprocess the image
            img = image.convert("RGB")
            img = img.resize(IMG_SIZE)
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            # Predict
            pred = model.predict(img_array)
            pred_class = np.argmax(pred, axis=1)[0]
            confidence = np.max(pred) * 100
            
            predicted_label = class_names[pred_class]
            
            # Display Prediction
            if predicted_label == "Cat":
                st.success(f"🐱 It's a **{predicted_label}**!")
            else:
                st.success(f"🐶 It's a **{predicted_label}**!")
                
            st.info(f"Confidence: **{confidence:.2f}%**")