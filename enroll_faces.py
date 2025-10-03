#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep 24 18:46:40 2025

@author: muhammadkhan
"""

import os
import uuid
import json
import numpy as np
from deepface import DeepFace

# --- CONFIGURATION ---
# Folder with source images of known people
INPUT_DIR = "/Users/muhammadkhan/Desktop/face_database"

# Folder where embeddings and manifest will be saved
OUTPUT_DIR = "/Users/muhammadkhan/Desktop/embeddings_db"

# Manifest file to map UUIDs to names
MANIFEST_FILE = os.path.join(OUTPUT_DIR, "embeddings_manifest.json")

# Model used for generating embeddings (should match your recognition script)
MODEL_NAME = "VGG-Face"

def enroll_faces():
    """
    Processes images from the input directory, generates face embeddings,
    and saves them with a unique ID and a manifest file.
    """
    # 1. Setup: Create output directory and initialize manifest
    if not os.path.exists(INPUT_DIR):
        print(f"ERROR: Input directory not found at {INPUT_DIR}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    manifest = {}
    
    print(f"Starting enrollment for images in: {INPUT_DIR}")
    print(f"Embeddings will be saved in: {OUTPUT_DIR}\n")

    # 2. Loop through all images in the input directory
    for filename in os.listdir(INPUT_DIR):
        # Check for valid image files
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_path = os.path.join(INPUT_DIR, filename)
            
            try:
                # 3. Generate the facial embedding
                # DeepFace.represent returns a list of objects, we take the first
                embedding_objs = DeepFace.represent(
                    img_path=image_path, 
                    model_name=MODEL_NAME, 
                    enforce_detection=True # Fails if no face is found
                )
                embedding = embedding_objs[0]["embedding"]
                
                # 4. Generate a unique ID and extract the person's name
                unique_id = str(uuid.uuid4())
                person_name = os.path.splitext(filename)[0].replace("_", " ").title()

                # 5. Save the embedding as a .npy file
                embedding_np = np.array(embedding)
                output_path = os.path.join(OUTPUT_DIR, f"{unique_id}.npy")
                np.save(output_path, embedding_np)

                # 6. Add the new entry to our manifest dictionary
                manifest[unique_id] = person_name
                
                print(f"  [SUCCESS] Processed '{person_name}' -> {unique_id}")

            except ValueError as e:
                # This happens if DeepFace can't find a face in the image
                print(f"  [SKIPPED] Could not find a face in {filename}. Error: {e}")
            except Exception as e:
                print(f"  [ERROR] An unexpected error occurred with {filename}. Error: {e}")

    # 7. Save the completed manifest file
    with open(MANIFEST_FILE, 'w') as f:
        json.dump(manifest, f, indent=4)

    print(f"\n✅ Enrollment complete. {len(manifest)} embeddings saved.")
    print(f"Manifest file created at: {MANIFEST_FILE}")

if __name__ == "__main__":
    enroll_faces()