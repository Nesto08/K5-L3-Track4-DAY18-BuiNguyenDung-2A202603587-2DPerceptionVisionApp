import time
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from ultralytics import YOLO

from common import MODELS, NAMES, get_images

st.set_page_config(
    page_title="TrafficVision",
    page_icon="🚗",
    layout="wide"
)

st.title("TrafficVision")
st.caption(
    "Day 18 | 2D Traffic Perception and Object Counting"
)

st.info(
    "Experimental perception application. "
    "Not a safety-certified driving system."
)


@st.cache_resource
def load_model():
    return YOLO(str(MODELS / "final.pt"))


if not (MODELS / "final.pt").exists():
    st.error("Train the model before starting the app.")
    st.stop()

model = load_model()

device = 0 if torch.cuda.is_available() else "cpu"

conf_path = MODELS / "conf.txt"

confidence = (
    float(conf_path.read_text().strip())
    if conf_path.exists() else 0.25
)

st.sidebar.header("Configuration")
st.sidebar.write(f"Device: {device}")
st.sidebar.write(f"Validation confidence: {confidence}")

mode = st.sidebar.radio(
    "Image source",
    ["Upload image", "Dataset sample"]
)

image = None

if mode == "Upload image":
    upload = st.file_uploader(
        "Upload a traffic image",
        type=["png", "jpg", "jpeg"]
    )

    if upload is not None:
        buffer = np.frombuffer(
            upload.getvalue(), dtype=np.uint8
        )
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

        if image is None:
            st.error("Invalid image")
            st.stop()

else:
    split = st.sidebar.selectbox(
        "Dataset split", ["train", "val", "test"]
    )

    images = get_images(split)

    selected = st.sidebar.selectbox(
        "Image",
        images,
        format_func=lambda path: path.name
    )

    image = cv2.imread(str(selected))

if image is None:
    st.write("Choose an image to begin.")
    st.stop()

start = time.perf_counter()

result = model.predict(
    image,
    conf=confidence,
    imgsz=640,
    device=device,
    verbose=False
)[0]

if torch.cuda.is_available():
    torch.cuda.synchronize()

latency = (time.perf_counter() - start) * 1000

counts = Counter(
    int(box.cls.item()) for box in result.boxes
)

cols = st.columns(4)

cols[0].metric("Cars", counts[0])
cols[1].metric("People", counts[1])
cols[2].metric("Bicycles", counts[2])
cols[3].metric("Latency", f"{latency:.1f} ms")

left, right = st.columns(2)

with left:
    st.subheader("Original image")
    st.image(image, channels="BGR")

with right:
    st.subheader("Detection result")
    st.image(result.plot(), channels="BGR")

st.subheader("Object statistics")

table = pd.DataFrame({
    "Class": NAMES,
    "Count": [counts[i] for i in range(3)]
})

st.dataframe(table, hide_index=True)
st.bar_chart(table.set_index("Class"))

if counts[1] + counts[2] > 0:
    st.warning(
        "People or bicycles detected in the image. "
        "Review the scene carefully."
    )
else:
    st.write("No people or bicycles detected.")

st.caption(
    "A missing detection does not guarantee "
    "that an object is absent."
)

success, encoded = cv2.imencode(
    ".jpg", result.plot()
)

if success:
    st.download_button(
        "Save detection image",
        encoded.tobytes(),
        file_name="trafficvision-demo.jpg",
        mime="image/jpeg"
    )