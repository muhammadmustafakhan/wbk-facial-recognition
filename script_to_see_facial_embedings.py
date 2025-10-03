#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep 24 18:52:57 2025

@author: muhammadkhan
"""

import numpy as np

# Define the path to your .npy file
file_path = "/Users/muhammadkhan/Desktop/embeddings_db/87a0b6df-6884-4dd9-9176-1a32ed5ecb05.npy"

try:
    # Load the data from the file into a NumPy array
    my_embedding = np.load(file_path)

    # Now you can work with the data
    print("Successfully loaded the embedding!")
    print("Shape of the array:", my_embedding.shape)
    print("First 5 values:", my_embedding[:5])

except FileNotFoundError:
    print(f"Error: The file was not found at {file_path}")
except Exception as e:
    print(f"An error occurred: {e}")