import os
import time
import psutil
import torch
import numpy as np
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

import sys
# Add project root to sys.path to import config
sys.path.append(str(Path(__file__).parent.parent))
import config

class GPTDataLoader:
    def __init__(self, split="train", device=None):
        """
        Initializes the dataset loader using numpy.memmap to avoid loading the full dataset into RAM.
        """
        self.split = split
        if split == "train":
            self.data_path = config.TRAIN_DATA_PATH
        elif split == "val":
            self.data_path = config.VAL_DATA_PATH
        else:
            raise ValueError("split must be 'train' or 'val'")
        
        self.device = device if device is not None else config.DEVICE
        self.block_size = config.BLOCK_SIZE
        self.batch_size = config.BATCH_SIZE
        
        # 1. Use numpy.memmap; 4. dtype: np.uint32
        self.data = np.memmap(self.data_path, dtype=np.uint32, mode='r')
        
        # 5. Store dataset length
        self.length = len(self.data)
        self.tokens_seen = 0
        
        self.console = Console()
        self.show_dataset_info()

    def __len__(self):
        """6. Implement __len__()"""
        return self.length

    def get_batch(self):
        """
        7. Implement get_batch()
        Randomly samples positions and generates x, y as torch.long
        Outputs shape [BATCH_SIZE, BLOCK_SIZE] and moves tensors automatically to DEVICE.
        """
        # Randomly sample start positions
        # Max index is length - block_size - 1 because y needs the next token
        ix = torch.randint(self.length - self.block_size - 1, (self.batch_size,))
        
        # Use vectorized list comprehension for extraction (avoids unnecessary copies compared to advanced indexing)
        x_numpy = np.stack([self.data[i : i + self.block_size] for i in ix])
        y_numpy = np.stack([self.data[i + 1 : i + 1 + self.block_size] for i in ix])
        
        # Convert to torch.long as required and move to device
        x = torch.from_numpy(x_numpy.astype(np.int64)).to(self.device)
        y = torch.from_numpy(y_numpy.astype(np.int64)).to(self.device)
        
        return x, y

    def show_dataset_info(self):
        """Displays a professional terminal dashboard for the dataset loader."""
        table = Table(show_header=False, box=None)
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Split", self.split)
        table.add_row("Dataset Path", str(self.data_path))
        table.add_row("Dataset Size", f"{self.data_path.stat().st_size / (1024**2):.2f} MB")
        table.add_row("Total Tokens", f"{self.length:,}")
        table.add_row("Block Size", str(self.block_size))
        table.add_row("Batch Size", str(self.batch_size))
        table.add_row("Device", str(self.device))
        
        tokens_per_batch = self.batch_size * self.block_size
        table.add_row("Estimated Tokens Per Batch", f"{tokens_per_batch:,}")

        panel = Panel(
            table,
            title="[bold yellow]RADIVERSE GPT V2 DATASET LOADER[/bold yellow]",
            expand=False,
            border_style="yellow"
        )
        self.console.print(panel)

    def show_memory_usage(self):
        """Displays memory usage statistics for GPU and CPU."""
        table = Table(title="[bold red]MEMORY MONITORING[/bold red]", show_header=True, header_style="bold magenta")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", justify="right")

        if self.device.type == "cuda":
            gpu_used = torch.cuda.memory_allocated(self.device) / (1024 ** 2)
            gpu_reserved = torch.cuda.memory_reserved(self.device) / (1024 ** 2)
            table.add_row("GPU Memory Used", f"{gpu_used:.2f} MB")
            table.add_row("GPU Memory Reserved", f"{gpu_reserved:.2f} MB")
        else:
            table.add_row("GPU Memory Used", "N/A (CPU)")
            table.add_row("GPU Memory Reserved", "N/A (CPU)")
            
        cpu_mem = psutil.virtual_memory().percent
        table.add_row("CPU Memory Usage", f"{cpu_mem}%")
        
        tokens_per_batch = self.batch_size * self.block_size
        table.add_row("Tokens Per Batch", f"{tokens_per_batch:,}")

        self.console.print(table)

    def show_batch_info(self):
        """Displays tokens per batch."""
        tokens_per_batch = self.batch_size * self.block_size
        self.console.print(f"[bold cyan]Tokens Per Batch:[/bold cyan] {tokens_per_batch:,}")

    # ==========================================
    # FUTURE TRAINING COMPATIBILITY
    # ==========================================
    def update_tokens_seen(self, batch_tokens):
        self.tokens_seen += batch_tokens

    def estimate_training_progress(self):
        total_training_tokens = self.length
        if total_training_tokens == 0: return 0.0
        return (self.tokens_seen / total_training_tokens) * 100.0

    def estimate_epoch_progress(self):
        # Maps closely to training progress for a single epoch traversal
        return self.estimate_training_progress()
