import os
from pathlib import Path

# Limit the Rust tokenizers library to 4 CPU threads (adjust if needed)
# This prevents it from using 100% of your CPU and freezing your system
os.environ["RAYON_RS_NUM_CPUS"] = "4"

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer


# ====================================================
# CONFIG
# ====================================================

INPUT_FILE = (
    "tokenizer/combined_cleaned.txt"
)

OUTPUT_FILE = (
    "tokenizer/tokenizer.json"
)

VOCAB_SIZE = 32000

SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[BOS]",
    "[EOS]"
]


# ====================================================
# TRAIN TOKENIZER
# ====================================================

def train_tokenizer():

    print("\n" + "=" * 60)
    print("TRAINING BPE TOKENIZER")
    print("=" * 60)

    tokenizer = Tokenizer(
        BPE(
            unk_token="[UNK]"
        )
    )

    tokenizer.pre_tokenizer = (
        Whitespace()
    )

    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True
    )

    print(
        f"\nVocabulary Size : "
        f"{VOCAB_SIZE:,}"
    )

    print(
        f"Training File   : "
        f"{INPUT_FILE}"
    )

    print("\nTraining Tokenizer (this may take a few minutes depending on file size)...")
    # Built-in Rust progress tracking handles the progress bar for BPE merges!
    tokenizer.train(
        [INPUT_FILE],
        trainer
    )

    print("Saving tokenizer...")
    tokenizer.save(
        OUTPUT_FILE
    )

    vocab_size = tokenizer.get_vocab_size()

    print("\n" + "=" * 60)
    print("TOKENIZER TRAINING COMPLETED")
    print("=" * 60)

    print(
        f"Vocabulary Learned : "
        f"{vocab_size:,}"
    )

    print(
        f"Tokenizer Saved To : "
        f"{OUTPUT_FILE}"
    )

    print("=" * 60)


# ====================================================
# MAIN
# ====================================================

if __name__ == "__main__":

    if not Path(INPUT_FILE).exists():

        print(
            f"\nERROR: {INPUT_FILE} not found."
        )

    else:

        train_tokenizer()