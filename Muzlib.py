# Muzlib.py

import os
import numpy as np
import librosa
import soundfile as sf
from config import (
    SR, N_FFT, HOP_LENGTH,
    INPUT_FRAMES, OUTPUT_FRAMES,
    FREQ_BINS, LATENT_DIM,
    LATENT_ENCODER_PATH, SEQUENCE_MODEL_PATH,
    SEGMENT_WAV, GENERATED_WAV
)


# === AUDIO LOADING ===
def load_audio(file_path):
    y, _ = librosa.load(file_path, sr=SR, mono=True)
    return y

# === STFT EXTRACTION ===
def compute_log_stft(y):
    stft = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH, window='hann')
    mag = np.abs(stft)
    log_mag = np.log1p(mag)
    return log_mag.T  # shape: (time_frames, freq_bins)

# === NORMALIZATION ===
def normalize(log_mag):
    mean = np.mean(log_mag)
    std = np.std(log_mag)
    return ((log_mag - mean) / std).astype(np.float16)

# === INVERSE STFT ===
def stft_to_waveform(log_mag):
    mag = np.expm1(log_mag.astype(np.float32))  # undo log1p
    stft_matrix = mag.T  # shape: (freq_bins, time_frames)
    waveform = librosa.griffinlim(stft_matrix, n_fft=N_FFT, hop_length=HOP_LENGTH)
    return waveform


