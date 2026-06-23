import torch
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

# =====================================================
# DATA PATHS
# =====================================================
TRAIN_DATA_PATH = Path("mixed/train.bin")
VAL_DATA_PATH = Path("mixed/val.bin")

# =====================================================
# TOKENIZER SETTINGS
# =====================================================
TOKENIZER_PATH = Path("tokenizer/tokenizer.json")
VOCAB_SIZE = 32000

# =====================================================
# MODEL SETTINGS
# =====================================================
EMBED_DIM = 512
NUM_HEADS = 8
NUM_LAYERS = 12
HEAD_DIM = 64
FFN_DIM = 2048
BLOCK_SIZE = 2048

# =====================================================
# TRAINING SETTINGS
# =====================================================
BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 2
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1
MAX_STEPS = 100000
WARMUP_STEPS = 2000
DROPOUT = 0.1
GRAD_CLIP = 1.0

# =====================================================
# OPTIMIZATION SETTINGS
# =====================================================
USE_GRADIENT_CHECKPOINTING = True
USE_TORCH_COMPILE = False

# =====================================================
# CHECKPOINT SETTINGS
# =====================================================
CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_INTERVAL = 5000

# =====================================================
# PAUSE / RESUME SETTINGS
# =====================================================
ENABLE_AUTO_PAUSE = True
AUTO_PAUSE_HOURS = 4
EMERGENCY_CHECKPOINT_MINUTES = 15

# =====================================================
# LOGGING SETTINGS
# =====================================================
VERBOSE_INIT = False

# =====================================================
# DEVICE SETTINGS
# =====================================================
# AUTO CUDA DETECTION
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    DEVICE_NAME = torch.cuda.get_device_name(0)
else:
    DEVICE = torch.device("cpu")
    DEVICE_NAME = "CPU"

def print_config_summary():
    console = Console()
    table = Table(show_header=False, box=None)
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="magenta")

    table.add_row("Device", str(DEVICE))
    table.add_row("GPU Name", DEVICE_NAME)
    table.add_row("Block Size", str(BLOCK_SIZE))
    table.add_row("Batch Size", str(BATCH_SIZE))
    table.add_row("Vocabulary Size", str(VOCAB_SIZE))

    panel = Panel(
        table,
        title="[bold blue]RADIVERSE GPT V2 CONFIGURATION[/bold blue]",
        expand=False,
        border_style="blue"
    )
    console.print(panel)

if __name__ == "__main__":
    print_config_summary()
