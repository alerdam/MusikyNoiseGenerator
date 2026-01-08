# segmenter.py

import os
import librosa
import soundfile as sf

'''
input prep for rollout engine (GenAudio.py)
'''

# === CONFIG ===
SR = 22050  # Sample rate
SEGMENT_SEC = 10  # Duration of segment to save

# === SEGMENT SAVER ===
def save_segment(audio_path, start_sec=0, out_path="segment.wav"):
    # Load full audio
    y, _ = librosa.load(audio_path, sr=SR, mono=True)

    # Compute start and end samples
    start_sample = int(start_sec * SR)
    end_sample = start_sample + int(SEGMENT_SEC * SR)

    # Clip to audio length
    segment = y[start_sample:end_sample]

    # Save segment
    sf.write(out_path, segment, SR)
    print(f"✅ Saved 10-second segment to: {out_path}")

# === RUN ===
if __name__ == "__main__":
    audio_path = "musik/ruh.mp3"       # Your input file
    save_segment(audio_path, start_sec=180, out_path="segment.mp3")