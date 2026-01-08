# GenAudio.py

import os
import numpy as np
import librosa
import soundfile as sf
from tensorflow import keras
from config import (
    SR, N_FFT, HOP_LENGTH,
    INPUT_FRAMES, OUTPUT_FRAMES,
    FREQ_BINS, LATENT_DIM,
    LATENT_ENCODER_PATH, SEQUENCE_MODEL_PATH,
    SEGMENT_WAV, GENERATED_WAV
)
import Muzlib as Muzlib

# === ROLLOUT ENGINE ===
def rollout_from_mp3(mp3_path, ratio=0.3):
    base = os.path.basename(mp3_path).replace(".mp3", "")
    print(f"Working on {base}")

    # === Load and preprocess ===
    y = Muzlib.load_audio(mp3_path)
    log_mag = Muzlib.compute_log_stft(y)
    log_mag = Muzlib.normalize(log_mag)

    total_frames = len(log_mag)
    target_frames = int(total_frames * ratio)

    # === Load models ===
    latent_encoder = keras.models.load_model(LATENT_ENCODER_PATH)
    sequence_model = keras.models.load_model(SEQUENCE_MODEL_PATH)

    # === Latent from final segment ===
    segment = log_mag[-(INPUT_FRAMES + OUTPUT_FRAMES):]

    # Pad if too short
    if segment.shape[0] < (INPUT_FRAMES + OUTPUT_FRAMES):
        pad_len = (INPUT_FRAMES + OUTPUT_FRAMES) - segment.shape[0]
        segment = np.pad(segment, ((pad_len, 0), (0, 0)), mode="constant")

    full_stft = segment[np.newaxis].astype(np.float32)
    latent = latent_encoder.predict(full_stft)[0].astype(np.float16)
    latent = latent[np.newaxis]

    # === Seed: last INPUT_FRAMES ===
    seed_X = log_mag[-INPUT_FRAMES:]
    if seed_X.shape[0] < INPUT_FRAMES:
        pad_len = INPUT_FRAMES - seed_X.shape[0]
        seed_X = np.pad(seed_X, ((pad_len, 0), (0, 0)), mode="constant")

    current_input = seed_X.copy()
    generated = []

    steps = int(np.ceil(target_frames / OUTPUT_FRAMES))
    for i in range(steps):
        input_batch = current_input[np.newaxis].astype(np.float32)
        next_Y = sequence_model.predict([input_batch, latent])[0]
        generated.append(next_Y)
        current_input = np.concatenate([current_input, next_Y], axis=0)[-INPUT_FRAMES:]

    print(f"Done: {base}")
    print("=" * 10)
    return np.concatenate(generated, axis=0)

# === RUN ===
if __name__ == "__main__":
    generated_stft = rollout_from_mp3(SEGMENT_WAV, ratio=0.3)
    waveform = Muzlib.stft_to_waveform(generated_stft)
    sf.write(GENERATED_WAV, waveform, SR)