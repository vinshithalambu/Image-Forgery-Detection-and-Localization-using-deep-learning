import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2

# -----------------------------
# Load Model
# -----------------------------
model = tf.keras.models.load_model("model.h5")

st.set_page_config(page_title="Image Forgery Detection", layout="centered")

st.title("🔍 Image Forgery Detection & Localization")
st.write("Upload an image to detect forgery and visualize suspicious regions.")

# -----------------------------
# Grad-CAM Function
# -----------------------------
def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if isinstance(predictions, list):
             predictions = predictions[0]

        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

# -----------------------------
# Find Last Conv Layer Automatically
# -----------------------------
def get_last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    return None

# -----------------------------
# File Upload
# -----------------------------
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=500)

    # -----------------------------
    # Preprocess
    # -----------------------------
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # -----------------------------
    # Prediction
    # -----------------------------
    prediction = model.predict(img_array)
    confidence = float(prediction[0][0])

    st.subheader("Prediction Result")

    if confidence > 0.5:
        st.error(f"🔴 Forged Image Detected (Confidence: {confidence:.2f})")
    else:
        st.success(f"🟢 Authentic Image (Confidence: {1-confidence:.2f})")

    # -----------------------------
    # Grad-CAM Localization
    # -----------------------------
    st.subheader("Forgery Localization (Grad-CAM)")

    last_conv_layer_name = get_last_conv_layer(model)

    if last_conv_layer_name is not None:
        heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)

        heatmap = cv2.resize(heatmap, (image.size[0], image.size[1]))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

        superimposed_img = heatmap * 0.4 + np.array(image)
        superimposed_img = np.uint8(superimposed_img)

        st.image(superimposed_img, caption="Localized Suspicious Regions", width=500)
    else:
        st.warning("No convolution layer found for Grad-CAM.")