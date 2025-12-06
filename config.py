# Model Settings
MODEL_ID = "ibm-granite/granite-4.0-350m-base"
OUTPUT_DIR = "granite-glaive-r1-overnight"

# Training Hyperparameters
LEARNING_RATE = 2.5e-5
MAX_COMPLETION_LENGTH = 512
PER_DEVICE_BATCH_SIZE = 2
GRADIENT_ACCUMULATION = 4
NUM_GENERATIONS = 8
MAX_STEPS = 4560
SAVE_STEPS = 25
USE_BF16 = True

# Logging Settings
REPORT_TO = "wandb"          # <--- Changed from "none"
WANDB_PROJECT = "granite-grpo-tool-calling"
LOGGING_STEPS = 5           # Log metrics every 5 steps

# Data Settings
DATASET_ID = "glaiveai/glaive-function-calling-v2"
NUM_DATA_SAMPLES = None