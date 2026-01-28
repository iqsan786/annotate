import streamlit as st
import cv2
import os
import shutil
from math import ceil
from tempfile import NamedTemporaryFile

# ================== CONFIG ==================
BASE_DIR = "output"
IMAGES_DIR = os.path.join(BASE_DIR, "images")
ANNOTATORS_DIR = os.path.join(BASE_DIR, "annotators")

os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(ANNOTATORS_DIR, exist_ok=True)
# ============================================


def extract_frames(video_path, output_dir, frames_needed, prefix):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(total_frames // frames_needed, 1)

    count = 0
    saved = 0

    while cap.isOpened() and saved < frames_needed:
        ret, frame = cap.read()
        if not ret:
            break

        if count % step == 0:
            filename = f"{prefix}frame{saved:04d}.jpg"
            cv2.imwrite(os.path.join(output_dir, filename), frame)
            saved += 1

        count += 1

    cap.release()
    return saved


def split_for_annotators(image_dir, output_dir, workers):
    images = sorted([f for f in os.listdir(image_dir) if f.endswith(".jpg")])
    per_worker = ceil(len(images) / workers)

    for i in range(workers):
        worker_dir = os.path.join(output_dir, f"annotator_{i+1}")
        os.makedirs(worker_dir, exist_ok=True)

        start = i * per_worker
        end = start + per_worker

        for img in images[start:end]:
            shutil.copy(
                os.path.join(image_dir, img),
                os.path.join(worker_dir, img)
            )


# ================== STREAMLIT UI ==================

st.set_page_config(page_title="Video Annotation Pipeline", layout="centered")

st.title("🎥 Video → Image Annotation Pipeline")
st.write("Extract frames from videos and split images for annotation teams")

uploaded_videos = st.file_uploader(
    "Upload Videos",
    type=["mp4", "avi", "mov"],
    accept_multiple_files=True
)

frames_per_video = st.number_input(
    "Frames per video",
    min_value=10,
    max_value=2000,
    value=150,
    step=10
)

num_annotators = st.number_input(
    "Number of annotators",
    min_value=1,
    max_value=20,
    value=5
)

run_button = st.button("🚀 Run Pipeline")

if run_button:
    if not uploaded_videos:
        st.error("Please upload at least one video")
    else:
        st.info("Processing videos...")

        # Clear previous outputs
        shutil.rmtree(IMAGES_DIR, ignore_errors=True)
        shutil.rmtree(ANNOTATORS_DIR, ignore_errors=True)
        os.makedirs(IMAGES_DIR, exist_ok=True)
        os.makedirs(ANNOTATORS_DIR, exist_ok=True)

        progress = st.progress(0)
        total_videos = len(uploaded_videos)

        for idx, video in enumerate(uploaded_videos):
            with NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(video.read())
                temp_video_path = tmp.name

            extracted = extract_frames(
                temp_video_path,
                IMAGES_DIR,
                frames_per_video,
                prefix=f"video{idx+1}"
            )

            st.success(f"✔ {video.name}: {extracted} frames extracted")
            progress.progress((idx + 1) / total_videos)

        split_for_annotators(IMAGES_DIR, ANNOTATORS_DIR, num_annotators)

        st.success("🎉 Dataset ready for annotation!")
        st.write(f"📁 Images stored in {IMAGES_DIR}")
        st.write(f"👥 Split into {num_annotators} annotator folders")

        st.balloons()