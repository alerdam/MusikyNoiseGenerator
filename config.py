# config.py

# === Audio Parameters ===
SR = 22050
N_FFT = 1024
HOP_LENGTH = 512

# === Time Windows ===
INPUT_SEC = 10
OUTPUT_SEC = 3
INPUT_FRAMES = int(INPUT_SEC * SR / HOP_LENGTH)     # 129
OUTPUT_FRAMES = int(OUTPUT_SEC * SR / HOP_LENGTH)   # 43

# === Spectral Dimensions ===
FREQ_BINS = N_FFT // 2 + 1                          # 513
LATENT_DIM = 256

# === Derived Durations ===
FRAME_DURATION_SEC = HOP_LENGTH / SR
INPUT_DURATION_SEC = INPUT_FRAMES * FRAME_DURATION_SEC
OUTPUT_DURATION_SEC = OUTPUT_FRAMES * FRAME_DURATION_SEC

# === Training Parameters ===
EPOCHS = 3
BATCH_SIZE = 32

# === Directories ===
DATASET_DIR = "dataset"
LATENT_DIR = "latent_cache"

# === Model Paths ===
LATENT_ENCODER_PATH = "latent_encoder.keras"
SEQUENCE_MODEL_PATH = "sequence_model.keras"

# === Output Files ===
GENERATED_WAV = "generated_output.mp3"
SEGMENT_WAV = "segment.mp3"
