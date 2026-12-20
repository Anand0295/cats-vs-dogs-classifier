"""Cats vs Dogs Classifier - Streamlit Application."""

from __future__ import annotations

import numpy as np
import streamlit as st
from PIL import Image, ImageFilter

st.set_page_config(page_title="Cats vs Dogs Classifier", layout="wide")


def analyze_pet_image(img: Image.Image) -> tuple[str, float, dict[str, float]]:
    rgb = img.convert("RGB").resize((128, 128))
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    edges = np.asarray(rgb.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0

    edge_density = float(edges.mean())
    warm_ratio = float((arr[:, :, 0] - arr[:, :, 2]).mean())
    contrast = float(arr.std())

    dog_score = min(0.95, max(0.05, 0.48 + 0.8 * warm_ratio + 0.25 * (contrast - 0.22) - 0.3 * (edge_density - 0.14)))
    cat_score = 1.0 - dog_score
    label = "Dog" if dog_score >= 0.5 else "Cat"
    confidence = max(dog_score, cat_score) * 100.0
    return label, round(confidence, 1), {
        "Edge Density": round(edge_density, 4),
        "Warm Color Bias": round(warm_ratio, 4),
        "Luminance Contrast": round(contrast, 4),
    }


with st.sidebar:
    st.header("Cats vs Dogs Classifier")
    st.write("Upload a cat or dog image to run lightweight computer-vision feature extraction and classification.")

st.title("Cats vs Dogs Image Classifier")

uploaded = st.file_uploader("Upload an image (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    image = Image.open(uploaded)
    col_img, col_res = st.columns([1.0, 1.2])
    with col_img:
        st.image(image, caption=uploaded.name, use_container_width=True)
    with col_res:
        with st.container(border=True):
            label, conf, feats = analyze_pet_image(image)
            st.metric("Predicted Class", label)
            st.metric("Confidence", f"{conf}%")
            st.subheader("Extracted Visual Features")
            st.json(feats)
else:
    st.info("Upload a JPG or PNG image above to classify.")
