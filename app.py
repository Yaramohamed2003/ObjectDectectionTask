import streamlit as st
import numpy as np
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="License Plate Detector", page_icon="🚗")
st.title("🚗 License Plate Detection")
st.write("Upload a car image or take a photo, and the model will find the license plate.")

@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

conf = st.sidebar.slider("Confidence threshold", 0.1, 0.9, 0.4, 0.05)
source = st.radio("Input", ["Upload image", "Use camera"], horizontal=True)

if source == "Upload image":
    file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Take a photo")

if file is not None:
    image = Image.open(file).convert("RGB")
    result = model.predict(np.array(image), conf=conf, verbose=False)[0]

    annotated = result.plot()[:, :, ::-1]  # BGR -> RGB
    st.image(annotated, caption="Detection result", use_container_width=True)

    boxes = result.boxes.xyxy.cpu().numpy().astype(int)
    st.write(f"**Plates found:** {len(boxes)}")

    if len(boxes) > 0:
        st.subheader("Cropped plates")
        cols = st.columns(min(len(boxes), 3))
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            crop = np.array(image)[y1:y2, x1:x2]
            cols[i % len(cols)].image(crop, caption=f"Plate {i+1}")