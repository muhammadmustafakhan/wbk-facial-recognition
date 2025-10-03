import cv2
import os
from deepface import DeepFace
import time
import mediapipe as mp

# --- SETUP ---
DB_PATH = "/Users/muhammadkhan/Desktop/face_database" 
MODEL_NAME = "VGG-Face"
DETECTOR_BACKEND = "opencv"
RECOGNITION_INTERVAL = 5
MESH_DISPLAY_DURATION = 3  # seconds

cap = cv2.VideoCapture(0)
last_recognition_time = 0
identified_person = "Unknown"
mesh_visible = False
mesh_start_time = 0
mesh_color = (255, 200, 100)  # light blue default

if not os.path.exists(DB_PATH):
    print(f"ERROR: Database folder not found at {DB_PATH}")
    exit()

print("Database loaded successfully. Starting webcam...")

# MediaPipe FaceMesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False,
                                  max_num_faces=1,
                                  refine_landmarks=True,
                                  min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

while True:
    success, frame = cap.read()
    if not success:
        print("Failed to grab frame.")
        break

    flipped_frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(flipped_frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb_frame)
    current_time = time.time()

    if results.multi_face_landmarks:
        # Step 1: show mesh immediately (blue)
        if not mesh_visible:
            mesh_visible = True
            mesh_color = (255, 200, 100)  # light blue
            mesh_start_time = current_time
            identified_person = "Identifying..."

        # Step 2: Run recognition every interval
        if current_time - last_recognition_time > RECOGNITION_INTERVAL:
            last_recognition_time = current_time
            try:
                dfs = DeepFace.find(img_path=flipped_frame,
                                    db_path=DB_PATH,
                                    model_name=MODEL_NAME,
                                    detector_backend=DETECTOR_BACKEND,
                                    enforce_detection=False,
                                    silent=True)

                if dfs and not dfs[0].empty:
                    identity_path = dfs[0]['identity'][0]
                    file_name = os.path.basename(identity_path)
                    person_name = os.path.splitext(file_name)[0]
                    identified_person = person_name.replace("_", " ").title()
                    mesh_color = (0, 255, 0)  # green
                else:
                    identified_person = "Unknown"
                    mesh_color = (0, 0, 255)  # red

            except Exception:
                identified_person = "Unknown"
                mesh_color = (0, 0, 255)  # red

            mesh_start_time = current_time

        # Step 3: Draw face mesh
        for face_landmarks in results.multi_face_landmarks:
            mp_drawing.draw_landmarks(
                image=flipped_frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing.DrawingSpec(
                    color=mesh_color, thickness=1, circle_radius=1
                )
            )

        # Hide mesh after duration
        if current_time - mesh_start_time > MESH_DISPLAY_DURATION:
            mesh_visible = False

    # --- DISPLAY TEXT ---
    text_to_display = f"Identity: {identified_person}"
    cv2.putText(flipped_frame, text_to_display, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Real-Time Facial Recognition", flipped_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Application closed.")
