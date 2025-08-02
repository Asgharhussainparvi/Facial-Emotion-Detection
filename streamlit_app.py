import streamlit as st
import cv2
import numpy as np
from deepface import DeepFace

st.title("Facial Emotion Recognition")
st.write("Upload an image to detect the emotion.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read image as OpenCV format
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)
    st.image(image, channels="BGR", caption="Uploaded Image", use_column_width=True)

    # Convert to RGB for DeepFace
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Analyze emotion
    with st.spinner('Analyzing...'):
        result = DeepFace.analyze(rgb_image, actions=['emotion'], enforce_detection=False)
        emotion = result[0]['dominant_emotion']
        st.success(f"Detected Emotion: {emotion}") 