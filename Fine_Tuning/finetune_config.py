from pathlib import Path
import torch

# ==========================================

# DATA

# ==========================================

INSTRUCTION_DATA_PATH = Path(
"instruction_data/instruction_train.bin"
)

# ==========================================

# MODEL

# ==========================================

VOCAB_SIZE = 32000

# Keep same as pretrained model

BLOCK_SIZE = 2048

# ==========================================

# TRAINING

# ==========================================

# Same as pretrained run

BATCH_SIZE = 2

GRADIENT_ACCUMULATION_STEPS = 2

# Fine-tuning learning rate

LEARNING_RATE = 2e-5

WEIGHT_DECAY = 0.01

MAX_STEPS = 500

GRAD_CLIP = 1.0

# ==========================================

# CHECKPOINTS

# ==========================================

CHECKPOINT_INTERVAL = 100

CHECKPOINT_DIR = Path(
"Fine_Tuning/checkpoints"
)

# ==========================================

# DEVICE

# ==========================================

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
