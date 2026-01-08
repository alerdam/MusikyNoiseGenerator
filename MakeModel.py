# MakeModel.py

import os
import numpy as np
from tensorflow import keras
from config import (
    INPUT_FRAMES, OUTPUT_FRAMES, FREQ_BINS,
    LATENT_DIM, DATASET_DIR, LATENT_DIR,
    EPOCHS, BATCH_SIZE, LATENT_ENCODER_PATH, SEQUENCE_MODEL_PATH
)

def build_latent_encoder(input_shape):
    x_in = keras.Input(shape=input_shape)
    x = keras.layers.Conv1D(64, 3, activation='relu', padding='same')(x_in)
    x = keras.layers.MaxPooling1D(2)(x)
    x = keras.layers.Conv1D(128, 3, activation='relu', padding='same')(x)
    x = keras.layers.GlobalAveragePooling1D()(x)
    x_out = keras.layers.Dense(LATENT_DIM, dtype='float32')(x)
    return keras.Model(inputs=x_in, outputs=x_out)

def build_sequence_model():
    audio_input = keras.Input(shape=(INPUT_FRAMES, FREQ_BINS), dtype='float32')
    latent_input = keras.Input(shape=(LATENT_DIM,), dtype='float32')

    latent_expanded = keras.layers.RepeatVector(INPUT_FRAMES)(latent_input)
    merged = keras.layers.Concatenate()([audio_input, latent_expanded])

    x = keras.layers.Conv1D(128, 3, activation='relu', padding='same')(merged)
    x = keras.layers.Bidirectional(keras.layers.LSTM(128, return_sequences=True))(x)

    residual = keras.layers.Conv1D(FREQ_BINS, 1, padding='same')(audio_input)
    x = keras.layers.TimeDistributed(keras.layers.Dense(FREQ_BINS))(x)
    x = keras.layers.Add()([x, residual])

    output = x[:, -OUTPUT_FRAMES:, :]
    return keras.Model(inputs=[audio_input, latent_input], outputs=output)

def slice_segments(stft_matrix):
    total_frames = stft_matrix.shape[0]
    window = INPUT_FRAMES + OUTPUT_FRAMES
    stride = OUTPUT_FRAMES

    x_segments = []
    y_segments = []

    for start in range(0, total_frames - window, stride):
        x = stft_matrix[start : start + INPUT_FRAMES]
        y = stft_matrix[start + INPUT_FRAMES : start + window]
        x_segments.append(x)
        y_segments.append(y)

    return np.array(x_segments), np.array(y_segments)

def generate_latents(latent_encoder, X, Y):
    latent_list = []
    for i in range(len(X)):
        xy = np.concatenate([X[i], Y[i]], axis=0)[np.newaxis].astype(np.float32)
        latent_vec = latent_encoder.predict(xy)[0].astype(np.float16)
        latent_list.append(latent_vec)
    return np.stack(latent_list)

def train_model():
    os.makedirs(LATENT_DIR, exist_ok=True)

    latent_encoder = build_latent_encoder(input_shape=(INPUT_FRAMES + OUTPUT_FRAMES, FREQ_BINS))
    sequence_model = build_sequence_model()
    sequence_model.compile(optimizer='adam', loss='mse')

    files = [f for f in os.listdir(DATASET_DIR) if f.endswith(".npy")]

    for f in files:
        base = f.replace(".npy", "")
        stft_path = os.path.join(DATASET_DIR, f)
        latent_path = os.path.join(LATENT_DIR, f"{base}_latent.npy")

        stft = np.load(stft_path).astype(np.float16)
        X, Y = slice_segments(stft)

        if os.path.exists(latent_path):
            latent = np.load(latent_path).astype(np.float16)
            if latent.shape[0] != X.shape[0]:
                print(f"Latent mismatch for {base}, regenerating...")
                latent = generate_latents(latent_encoder, X, Y)
                np.save(latent_path, latent)
        else:
            latent = generate_latents(latent_encoder, X, Y)
            np.save(latent_path, latent)

        assert X.shape[0] == latent.shape[0] == Y.shape[0], "Mismatch in sample counts"

        print(f"Working on {base}")
        sequence_model.fit([X, latent], Y, batch_size=BATCH_SIZE, epochs=EPOCHS)
        print(f"Done: {base}")
        print("=" * 10)

    latent_encoder.save(LATENT_ENCODER_PATH)
    sequence_model.save(SEQUENCE_MODEL_PATH)

if __name__ == "__main__":
    train_model()