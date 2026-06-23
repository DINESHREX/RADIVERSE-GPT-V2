import os
import numpy as np
from pathlib import Path
from tokenizers import Tokenizer
import multiprocessing as mp
from tqdm import tqdm

# ====================================================
# CONFIG
# ====================================================

TOKENIZER_PATH = "tokenizer/tokenizer.json"

DATASETS = {
    # "dataset/tinystories.txt": "tokenized/tiny_tokens.bin",
    # "dataset/wikitext.txt": "tokenized/wiki_tokens.bin",
    "dataset/openwebtext.txt": "tokenized/owt_tokens.bin"
}

# OpenWebText has very long lines, so we use a small chunk size to prevent memory errors
CHUNK_SIZE = 1000 

# ====================================================
# MULTIPROCESSING WORKER
# ====================================================

# Global variable for the worker process
_tokenizer = None

def init_worker(tokenizer_path):
    global _tokenizer
    _tokenizer = Tokenizer.from_file(tokenizer_path)

def process_chunk(lines):
    # This runs in parallel on multiple cores
    encodings = _tokenizer.encode_batch(lines)
    
    # Pre-allocate array for extreme speed
    total_len = sum(len(e.ids) for e in encodings)
    arr = np.empty(total_len, dtype=np.uint32)
    
    idx = 0
    for e in encodings:
        length = len(e.ids)
        arr[idx : idx + length] = e.ids
        idx += length
        
    return arr

def chunk_generator(filepath):
    """Yields lists of strings (chunks) from the file."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        batch = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            batch.append(line)
            if len(batch) >= CHUNK_SIZE:
                yield batch
                batch = []
        if batch:
            yield batch

# ====================================================
# TOKENIZE FILE
# ====================================================

def tokenize_file(input_file, output_file):
    print("\n" + "=" * 60)
    print(f"Tokenizing: {input_file} (MULTIPROCESSING)")
    print("=" * 60)

    total_tokens = 0
    output_path = Path(output_file)
    
    # Overwrite any partially generated file
    with open(output_path, "wb") as out_f:
        
        # Use up to 4 CPU cores to prevent completely exhausting system RAM
        num_cores = min(4, max(1, mp.cpu_count() - 1))
        print(f"Using {num_cores} CPU cores for parallel tokenization...")
        
        with mp.Pool(processes=num_cores, initializer=init_worker, initargs=(TOKENIZER_PATH,)) as pool:
            
            gen = chunk_generator(input_file)
            
            # pool.imap processes chunks in parallel but yields results in original order!
            pbar = tqdm(
                pool.imap(process_chunk, gen),
                desc=f"Processing {Path(input_file).name}",
                unit=" chunk"
            )
            
            for token_array in pbar:
                # Write directly to binary file
                token_array.tofile(out_f)
                total_tokens += len(token_array)
                pbar.set_postfix({"Tokens": f"{total_tokens:,}"})

    file_size_gb = os.path.getsize(output_file) / (1024 ** 3)

    print("\nFinished!")
    print(f"Total Tokens : {total_tokens:,}")
    print(f"Output File  : {output_file}")
    print(f"File Size    : {file_size_gb:.2f} GB")
    print("=" * 60)

# ====================================================
# MAIN
# ====================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("PHASE 4 - TOKENIZATION (FAST MODE)")
    print("=" * 60)

    # Required for Windows multiprocessing
    mp.freeze_support()

    for input_file, output_file in DATASETS.items():
        tokenize_file(input_file, output_file)

    print("\n" + "=" * 60)
    print("TOKENIZATION COMPLETED")
    print("=" * 60)