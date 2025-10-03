#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sci-Fi Face Recognition with Face Mesh Overlay and BigQuery Phone Lookup
"""

import streamlit as st
import cv2
import os
from deepface import DeepFace
import time
import mediapipe as mp
import numpy as np
import bigquery_helper as bq  # import your BigQuery helper

# --- CONFIG ---
DB_PATH = "/Users/muhammadkhan/Desktop/face_database"
MODEL_NAME = "VGG-Face"
DETECTOR_BACKEND = "opencv"
RECOGNITION_INTERVAL = 5  # seconds between DeepFace runs
MESH_DISPLAY_DURATION = 3 # seconds mesh stays after identification

# --- CALLBACK AND STATE ---
if 'stop_camera' not in st.session_state:
    st.session_state.stop_camera = False

def stop_camera_callback():
    st.session_state.stop_camera = True

# MediaPipe setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# --- Streamlit UI ---
st.set_page_config(page_title="Sci-Fi Face Recognition", layout="wide")
st.title("🛰️ Real-Time Sci-Fi Face Recognition")
st.write("Look into the camera. A sci-fi mesh will scan your face and identify you.")

# Placeholders
frame_placeholder = st.empty()
identity_placeholder = st.empty()
phone_placeholder = st.empty()

st.button("⏹ Stop Camera", on_click=stop_camera_callback, key="stop_camera_button")

# Webcam capture
cap = cv2.VideoCapture(0)

last_recognition_time = 0
identified_person = "Unknown"
mesh_visible = False
mesh_start_time = 0
mesh_color = (255, 200, 100)  # blue initially

while cap.isOpened() and not st.session_state.stop_camera:
    success, frame = cap.read()
    if not success:
        st.error("❌ Failed to access webcam.")
        break

    flipped_frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(flipped_frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    current_time = time.time()

    if results.multi_face_landmarks:
        if not mesh_visible:
            mesh_visible = True
            mesh_color = (255, 200, 100)  # light blue
            mesh_start_time = current_time
            identified_person = "Identifying..."

        if current_time - last_recognition_time > RECOGNITION_INTERVAL:
            last_recognition_time = current_time
            try:
                dfs = DeepFace.find(
                    img_path=flipped_frame,
                    db_path=DB_PATH,
                    model_name=MODEL_NAME,
                    detector_backend=DETECTOR_BACKEND,
                    enforce_detection=False,
                    silent=True
                )

                if dfs and not dfs[0].empty:
                    identity_path = dfs[0]['identity'][0]
                    file_name = os.path.basename(identity_path)
                    person_name = os.path.splitext(file_name)[0]
                    identified_person = person_name.replace("_", " ").title()
                    mesh_color = (0, 255, 0)  # green

                    # --- BigQuery lookup ---
                    user_data = bq.fetch_user_data(person_name)  # fetch full row
                    
                    if user_data:
                        phone_placeholder.subheader("👤 User Record from BigQuery")
                    
                        # Option 1: Pretty JSON format
                        phone_placeholder.json(user_data)
                    
                        # Option 2: Table format (uncomment if you prefer a table)
                        # import pandas as pd
                        # phone_placeholder.table(pd.DataFrame([user_data]))
                    else:
                        phone_placeholder.warning(f"No record found for {person_name}")


                else:
                    identified_person = "Unknown"
                    mesh_color = (0, 0, 255)  # red
                    phone_placeholder.empty()

            except Exception as e:
                identified_person = "Unknown"
                mesh_color = (0, 0, 255)  # red
                phone_placeholder.empty()

            mesh_start_time = current_time

        # --- Draw mesh manually ---
        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = flipped_frame.shape
            points = []
            for lm in face_landmarks.landmark:
                x, y = int(lm.x * w), int(lm.y * h)
                points.append((x, y))

            for connection in mp_face_mesh.FACEMESH_TESSELATION:
                start_idx, end_idx = connection
                if start_idx < len(points) and end_idx < len(points):
                    cv2.line(flipped_frame, points[start_idx], points[end_idx], mesh_color, 1)

    if current_time - mesh_start_time > MESH_DISPLAY_DURATION:
        mesh_visible = False

    # --- Display Identity ---
    cv2.putText(flipped_frame, f"Identity: {identified_person}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    frame_rgb = cv2.cvtColor(flipped_frame, cv2.COLOR_BGR2RGB)
    frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
    identity_placeholder.subheader(f"🆔 {identified_person}")

cap.release()
st.write("✅ Camera stopped")
st.session_state.stop_camera = False
