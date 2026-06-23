import json
import numpy as np
from pathlib import Path
from tokenizers import Tokenizer

# ==========================================
# PATHS
# ==========================================

DATA_FILE = Path(
    "instruction_data/merged_instruction.json"
)

TOKENIZER_FILE = Path(
    "tokenizer/tokenizer.json"
)

OUTPUT_FILE = Path(
    "instruction_data/instruction_train.bin"
)

# ==========================================
# LOAD TOKENIZER
# ==========================================

print("Loading Tokenizer...")

tokenizer = Tokenizer.from_file(
    str(TOKENIZER_FILE)
)

# ==========================================
# LOAD DATA
# ==========================================

print("Loading Instruction Data...")

with open(
    DATA_FILE,
    "r",
    encoding="utf-8"
) as f:

    data = json.load(f)

print(f"Examples Loaded: {len(data)}")

# ==========================================
# BUILD TRAINING TEXT
# ==========================================

all_tokens = []

for sample in data:

    user_text = sample["user"].strip()
    assistant_text = sample["assistant"].strip()

    text = (
        f"User: {user_text}\n\n"
        f"Assistant: {assistant_text}\n\n"
    )

    ids = tokenizer.encode(text).ids

    all_tokens.extend(ids)

# ==========================================
# SAVE BIN
# ==========================================

tokens = np.array(
    all_tokens,
    dtype=np.uint32
)

tokens.tofile(
    OUTPUT_FILE
)

# ==========================================
# STATS
# ==========================================

print("\n================================")
print("Encoding Complete")
print("================================")

print(f"Examples      : {len(data):,}")
print(f"Total Tokens  : {len(tokens):,}")
print(f"Output File   : {OUTPUT_FILE}")

size_mb = OUTPUT_FILE.stat().st_size / (1024 * 1024)

print(f"File Size MB  : {size_mb:.2f}")