# STFT.py

import os
import numpy as np
import Muzlib as Muzlib
from config import DATASET_DIR

def extract_stft_from_folder(folder_path):
    os.makedirs(DATASET_DIR, exist_ok=True)
    for filename in os.listdir(folder_path):
        if filename.endswith(".mp3"):
            file_path = os.path.join(folder_path, filename)
            print(f"Extracting STFT: {filename}")

            # Use modular functions from createdFunctions
            y = Muzlib.load_audio(file_path)
            log_stft = Muzlib.compute_log_stft(y)        # shape: (frames, freq_bins)
            norm_stft = Muzlib.normalize(log_stft)       # float16 normalized

            # Save result
            out_path = os.path.join(DATASET_DIR, filename.replace(".mp3", ".npy"))
            np.save(out_path, norm_stft)
            print(f"Saved: {out_path} → shape: {norm_stft.shape}")

if __name__ == "__main__":
    extract_stft_from_folder("musik")