"""Streamlit demo: helmet detection on images, video or a local webcam."""
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO


@st.cache_resource
def load_model():
    return YOLO("best.pt")


def detect(frame, conf):
    """Return the annotated BGR frame and the number of bare heads."""
    result = load_model()(frame, conf=conf, verbose=False)[0]
    bare = sum(result.names[int(c)] == "no-helmet" for c in result.boxes.cls)
    return result.plot(), bare


def show(frame, conf, image_slot, status_slot):
    annotated, bare = detect(frame, conf)
    image_slot.image(annotated, channels="BGR")
    if bare:
        status_slot.error(f"{bare} detection(s) without a helmet")
    else:
        status_slot.success("No missing helmets detected")


def play(source, conf):
    capture = cv2.VideoCapture(source)
    image_slot, status_slot = st.empty(), st.empty()
    try:
        while capture.isOpened():
            ok, frame = capture.read()
            if not ok:
                break
            show(frame, conf, image_slot, status_slot)
    finally:
        capture.release()


st.title("Worksite Helmet Detector")
if not Path("best.pt").exists():
    st.error("best.pt not found. Train the model first (see README).")
    st.stop()

conf = st.sidebar.slider("Confidence threshold", 0.1, 0.9, 0.4)
mode = st.sidebar.radio("Input", ["Image", "Video", "Webcam"])

if mode == "Image":
    file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if file:
        data = np.frombuffer(file.getvalue(), np.uint8)
        show(cv2.imdecode(data, cv2.IMREAD_COLOR), conf, st.empty(), st.empty())
elif mode == "Video":
    file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
    if file:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / file.name
            path.write_bytes(file.getvalue())
            play(str(path), conf)
elif st.checkbox("Start webcam"):
    play(0, conf)
