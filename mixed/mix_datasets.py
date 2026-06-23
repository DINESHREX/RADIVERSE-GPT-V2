import os
import gc
import numpy as np
from pathlib import Path
from tqdm import tqdm

# =================================================
# CONFIGURATION
# =================================================

# We use a block size for GPT context window preservation.
# Shuffling individual tokens randomly destroys linguistic structure (Bag-of-Words).
# Shuffling blocks (e.g. 2048 tokens) preserves context while fully mixing datasets.
BLOCK_SIZE = 2048
SEED = 42

DATASETS = {
    "tiny": {"path": Path("tokenized/tiny_tokens.bin"), "ratio": 0.45},
    "wiki": {"path": Path("tokenized/wiki_tokens.bin"), "ratio": 0.20},
    "owt":  {"path": Path("tokenized/owt_tokens.bin"),  "ratio": 0.35}
}

OUTPUT_FILE = Path("mixed/final_dataset.bin")


# =================================================
# HELPER FUNCTIONS
# =================================================

def get_token_count(filepath):
    """Calculates total uint32 tokens in a binary file without loading it into RAM."""
    return os.path.getsize(filepath) // 4

def check_files():
    """Verify file existence and get token counts for error checking."""
    counts = {}
    for name, config in DATASETS.items():
        path = config["path"]
        if not path.exists():
            raise FileNotFoundError(f"Missing dataset file: {path}")
        counts[name] = get_token_count(path)
    return counts

def calculate_targets(available_counts):
    """
    Since WikiText only has ~123M tokens, a 1B target with a strict 20% WikiText ratio 
    is mathematically impossible. The maximum possible dataset size maintaining 
    the strict 45/20/35 ratio is bounded by WikiText.
    """
    max_total_based_on_wiki = available_counts["wiki"] / DATASETS["wiki"]["ratio"]
    target_total = min(1_000_000_000, max_total_based_on_wiki)
    
    # We compute everything in blocks to ensure context integrity
    target_total_blocks = int(target_total // BLOCK_SIZE)
    
    targets = {}
    for name, config in DATASETS.items():
        targets[name] = {
            "blocks": int(target_total_blocks * config["ratio"]),
            "tokens": int(target_total_blocks * config["ratio"]) * BLOCK_SIZE
        }
        
    return targets, target_total_blocks * BLOCK_SIZE

def sample_tokens(available_blocks, needed_blocks, rng):
    """Randomly sample required number of blocks using numpy random generator without replacement."""
    if needed_blocks > available_blocks:
        raise ValueError("Not enough blocks to satisfy the required dataset ratio.")
    return rng.choice(available_blocks, size=needed_blocks, replace=False)

def load_token_file(filepath, mode='r', shape=None):
    """Load token files using numpy.memmap to prevent loading the entire file into RAM."""
    if shape:
        return np.memmap(filepath, dtype=np.uint32, mode=mode, shape=shape)
    return np.memmap(filepath, dtype=np.uint32, mode=mode)

def save_dataset(out_memmap):
    """Safely flush and save the final memmap dataset to disk."""
    out_memmap.flush()
    del out_memmap
    gc.collect()

# =================================================
# MAIN MIXING LOGIC
# =================================================

def mix_datasets():
    print("\n" + "="*49)
    print("DATASET MIXING INITIALIZATION")
    print("="*49)
    
    # 3. Use reproducible random seed and numpy random generator
    rng = np.random.default_rng(seed=SEED)
    
    # 2. & 9. Verify files, token counts, and file existence
    available_counts = check_files()
    targets, final_total_tokens = calculate_targets(available_counts)
    
    # 4. Extract required amounts (tracked via block map)
    mixing_map = []
    
    for name, config in DATASETS.items():
        avail_tokens = available_counts[name]
        avail_blocks = avail_tokens // BLOCK_SIZE
        needed_blocks = targets[name]["blocks"]
        
        print(f"[{name.upper()}] Available tokens : {avail_tokens:,}")
        print(f"[{name.upper()}] Required tokens  : {targets[name]['tokens']:,}\n")
        
        # Sample the random blocks
        selected_blocks = sample_tokens(avail_blocks, needed_blocks, rng)
        
        # Add to mixing map
        for block_idx in selected_blocks:
            mixing_map.append((name, block_idx))
            
    # 6. Shuffle the mixing map to interweave T, W, O, T, O, W, T...
    print("Shuffling selected indices into final mixed sequence...")
    rng.shuffle(mixing_map)
    
    # 1. Load token files using numpy.memmap (Read-only mode avoids RAM blowout)
    memmaps = {}
    for name, config in DATASETS.items():
        memmaps[name] = load_token_file(config["path"], mode='r')
        
    # Pre-create the output file using memmap
    print(f"Allocating final output file ({final_total_tokens * 4 / (1024**3):.2f} GB)...")
    out_memmap = load_token_file(OUTPUT_FILE, mode='w+', shape=(final_total_tokens,))
    
    # 5. Merge them into one dataset by writing blocks sequentially
    # This prevents loading full arrays into RAM while perfectly copying the data.
    print("\nStarting memory-efficient mixing...")
    out_idx = 0
    for source_name, block_idx in tqdm(mixing_map, desc="Mixing blocks", unit="block"):
        start_in = block_idx * BLOCK_SIZE
        end_in = start_in + BLOCK_SIZE
        
        start_out = out_idx
        end_out = out_idx + BLOCK_SIZE
        
        # Fast memory-mapped copy
        out_memmap[start_out:end_out] = memmaps[source_name][start_in:end_in]
        out_idx += BLOCK_SIZE
        
    # 7. Save result
    save_dataset(out_memmap)
    del memmaps
    gc.collect()
    
    # 8. Print detailed statistics
    print("\n" + "="*49)
    print("DATASET MIXING REPORT")
    print("="*49)
    for name in DATASETS:
        print(f"{name.capitalize()} Available: {available_counts[name]:,}")
        print(f"{name.capitalize()} Used: {targets[name]['tokens']:,}\n")
        
    print(f"Final Tokens: {final_total_tokens:,}")
    print(f"Final File Size: {os.path.getsize(OUTPUT_FILE) / (1024**3):.2f} GB")
    print("="*49)


def main():
    mix_datasets()

if __name__ == "__main__":
    main()
