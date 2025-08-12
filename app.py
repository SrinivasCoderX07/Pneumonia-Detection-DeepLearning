import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image # type: ignore
import numpy as np
from gtts import gTTS
import os
import base64
from tempfile import NamedTemporaryFile

# Load model
model = tf.keras.models.load_model("pneumonia_model.h5")

# Streamlit UI
st.set_page_config(page_title="Pneumonia Detection", layout="centered")
st.title("🩺 Pneumonia Detection from Chest X-ray")
st.markdown("Upload a chest X-ray image and the model will predict if Pneumonia is detected.")

uploaded_file = st.file_uploader("Choose a chest X-ray image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = image.load_img(uploaded_file, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    st.image(img, caption="Uploaded Image", use_column_width=True)

    prediction = model.predict(img_array)
    label = "PNEUMONIA 🦠" if prediction[0][0] > 0.5 else "NORMAL ✅"
    confidence = prediction[0][0] if prediction[0][0] > 0.5 else 1 - prediction[0][0]

    st.subheader(f"**Prediction:** {label}")
    st.write(f"**Confidence:** {confidence * 100:.2f}%")

    # Voice output
    text_to_speak = f"The prediction is {label.replace('🦠','').replace('✅','')}"
    tts = gTTS(text=text_to_speak)
    with NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tts.save(tmp.name)
        audio_path = tmp.name
    audio_file = open(audio_path, 'rb')
    audio_bytes = audio_file.read()
    st.audio(audio_bytes, format='audio/mp3')

