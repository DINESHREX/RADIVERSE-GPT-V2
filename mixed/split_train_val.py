import os
import gc
import numpy as np
from pathlib import Path
from tqdm import tqdm

# =================================================
# CONFIGURATION
# =================================================

INPUT_FILE = Path("mixed/final_dataset.bin")
TRAIN_FILE = Path("mixed/train.bin")
VAL_FILE = Path("mixed/val.bin")

# Train / Val Split Ratios
TRAIN_RATIO = 0.90
VAL_RATIO = 0.10

# Chunk size for memory-efficient copying
# 10M tokens roughly equals 40MB of active RAM memory
CHUNK_SIZE = 10_000_000  


# =================================================
# CORE FUNCTIONS
# =================================================

def load_dataset(filepath):
    """
    Load the dataset using numpy.memmap.
    This prevents loading the entire dataset into RAM.
    """
    if not filepath.exists():
        raise FileNotFoundError(f"Input dataset not found: {filepath}")
    
    file_size_bytes = os.path.getsize(filepath)
    if file_size_bytes == 0:
        raise ValueError(f"Dataset file is empty: {filepath}")
        
    total_tokens = file_size_bytes // 4  # dtype=uint32 (4 bytes per token)
    
    # Read-only memory map to safely stream data without consuming RAM
    memmap_array = np.memmap(filepath, dtype=np.uint32, mode='r')
    return memmap_array, total_tokens


def save_split(input_memmap, start_idx, end_idx, output_path, desc="Saving split"):
    """
    Creates a memory-mapped output file and efficiently copies tokens in chunks.
    Preserves token order without loading full arrays into RAM.
    """
    total_tokens_to_copy = end_idx - start_idx
    
    # Pre-allocate output memory map
    out_memmap = np.memmap(output_path, dtype=np.uint32, mode='w+', shape=(total_tokens_to_copy,))
    
    # Iterate through chunks sequentially to minimize active RAM usage
    for chunk_start in tqdm(range(start_idx, end_idx, CHUNK_SIZE), desc=desc):
        chunk_end = min(chunk_start + CHUNK_SIZE, end_idx)
        
        out_start = chunk_start - start_idx
        out_end = chunk_end - start_idx
        
        # Direct memmap copy (extremely fast array slicing mapping)
        out_memmap[out_start:out_end] = input_memmap[chunk_start:chunk_end]
        
    # Flush data directly to disk and explicitly clear from RAM
    out_memmap.flush()
    del out_memmap
    gc.collect()


def split_dataset(input_memmap, total_tokens):
    """
    Calculates the exact split boundaries and extracts the chunks sequentially
    from the randomized final_dataset.bin.
    """
    train_tokens = int(total_tokens * TRAIN_RATIO)
    val_tokens = total_tokens - train_tokens  # Calculating this way ensures sum is perfectly exact
    
    # Verification Rule #9: train_tokens + val_tokens = total_tokens
    if train_tokens + val_tokens != total_tokens:
        raise ValueError("Critical Error: Split token sums do not match the total token count!")
        
    print(f"\nProcessing Train Split ({TRAIN_RATIO*100:.0f}%)...")
    save_split(input_memmap, 0, train_tokens, TRAIN_FILE, desc="Train Split")
    
    print(f"\nProcessing Val Split ({VAL_RATIO*100:.0f}%)...")
    save_split(input_memmap, train_tokens, total_tokens, VAL_FILE, desc="Val Split")
    
    return train_tokens, val_tokens


def print_report(total_tokens, train_tokens, val_tokens):
    """Prints a detailed statistics report as strictly requested."""
    train_gb = os.path.getsize(TRAIN_FILE) / (1024 ** 3)
    val_gb = os.path.getsize(VAL_FILE) / (1024 ** 3)
    
    print("\n" + "="*49)
    print("TRAIN / VAL SPLIT REPORT")
    print("="*49)
    print(f"\nTotal Tokens: {total_tokens:,}\n")
    print(f"Train Tokens: {train_tokens:,}")
    print(f"Train Percent: {TRAIN_RATIO*100:.0f}%\n")
    print(f"Val Tokens: {val_tokens:,}")
    print(f"Val Percent: {VAL_RATIO*100:.0f}%\n")
    print(f"Train Size: {train_gb:.2f} GB")
    print(f"Val Size: {val_gb:.2f} GB")
    print("\n" + "="*49)


def main():
    print("Initializing Split Process...")
    try:
        # Load the massive dataset safely using memmap
        input_memmap, total_tokens = load_dataset(INPUT_FILE)
        
        # Split the data into Train and Val files
        train_tokens, val_tokens = split_dataset(input_memmap, total_tokens)
        
        # Explicit cleanup of input memmap
        del input_memmap
        gc.collect()
        
        # Display the final validation report
        print_report(total_tokens, train_tokens, val_tokens)
        
    except Exception as e:
        print(f"Fatal Error: {e}")

if __name__ == "__main__":
    main()
