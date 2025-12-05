# Model Settings
MODEL_ID = "ibm-granite/granite-4.0-350m-base"
OUTPUT_DIR = "granite-glaive-tool-caller"

# Training Hyperparameters
LEARNING_RATE = 2e-5
MAX_COMPLETION_LENGTH = 512  # Increased to prevent cutoff
PER_DEVICE_BATCH_SIZE = 2    # Low for 8GB VRAM
GRADIENT_ACCUMULATION = 4    # Simulates batch size of 8
NUM_GENERATIONS = 8          # High number of samples for better GRPO
MAX_STEPS = 200
USE_BF16 = True              # Recommended for RTX 4070

# Data Settings
DATASET_ID = "glaiveai/glaive-function-calling-v2"
NUM_DATA_SAMPLES = 2000      # Load enough data to filter through