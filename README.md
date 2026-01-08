# Musiky Noise Generator

Musiky Noise Generator is an experimental deep learning project aimed at exploring neural music synthesis. It treats music as a high-dimensional time-series signal and attempts to generate musical continuations using a Sequence-to-Sequence (Seq2Seq) approach.

> **Note:** This project is an experimental personal project. It is a playground for testing signal processing techniques and latent space representations in audio.

## 🧪 The Method

Instead of working with raw waveforms, the project focuses on spectral representations to capture the "texture" of music.

### 1. Signal Processing (The Input)
The system uses **Short-Time Fourier Transform (STFT)** to convert audio into the frequency domain. 
* **Feature Extraction**: Raw audio is transformed into Log-Magnitude Spectrograms.
* **Normalization**: Statistical normalization is applied to stabilize the training process for the neural network.

### 2. Architecture
The core consists of a hybrid model:
* **Latent Encoder**: A CNN-based encoder that compresses 13-second audio segments into a **256-dimensional Latent Vector**. This vector acts as a "style summary" of the music.
* **Seq2Seq Predictor**: A **Bidirectional LSTM** network that takes the current audio sequence and the latent vector to predict the next spectral frames.
* **Residual Connections**: Implemented to preserve spectral information across layers.

### 3. Audio Reconstruction (The Output)
Since the model predicts magnitude spectrograms, the phase information is lost. The project utilizes the **Griffin-Lim Algorithm** to iteratively reconstruct the phase and synthesize the final waveform.


## 🏗 Project Architecture
* `STFT.py`: Feature extraction and preprocessing.
* `MakeModel.py`: Model architecture and training logic.
* `GenAudio.py`: The rollout engine for audio synthesis.
* `Muzlib.py`: Core utility functions for audio I/O and normalization.
* `config.py`: Centralized hyperparameters (Sample rate, FFT size, etc.).

## 🚀 Future Work
* Transitioning to a **Variational Autoencoder (VAE)** for a more structured latent space.
* Implementing **Attention Mechanisms** to improve long-term musical coherence.
* Exploring **Edge AI** possibilities by optimizing the model for microcontrollers like ESP32.

## 📜 License
This project is licensed under the **MIT License**. You are free to use, modify, and distribute the code for personal or commercial purposes.
