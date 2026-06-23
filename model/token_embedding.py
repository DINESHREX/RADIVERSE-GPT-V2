import torch
import torch.nn as nn
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

import sys
from pathlib import Path
# Add project root to sys.path to import config
sys.path.append(str(Path(__file__).parent.parent))
import config

class TokenEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.vocab_size = config.VOCAB_SIZE
        self.embed_dim = config.EMBED_DIM
        
        # Create embedding layer
        self.embedding = nn.Embedding(self.vocab_size, self.embed_dim)
        
        # Calculate parameter count
        self.param_count = self.vocab_size * self.embed_dim
        
        self.console = Console()
        self._display_initialization()

    def forward(self, x):
        """
        Convert token IDs into dense embedding vectors.
        Input: [BATCH_SIZE, BLOCK_SIZE] of token IDs
        Output: [BATCH_SIZE, BLOCK_SIZE, EMBED_DIM] of embeddings
        """
        return self.embedding(x)

    def show_embedding_info(self):
        """Displays vocabulary size, embedding dimension, parameters, and output shape info."""
        table = Table(show_header=False, box=None)
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Vocabulary Size", f"{self.vocab_size:,}")
        table.add_row("Embedding Dimension", f"{self.embed_dim:,}")
        table.add_row("Embedding Parameters", f"{self.param_count:,}")
        table.add_row("Expected Output Shape", f"[B, T, {self.embed_dim}]")

        if getattr(config, 'VERBOSE_INIT', True):
            panel = Panel(
                table,
                title="[bold blue]TOKEN EMBEDDING DASHBOARD[/bold blue]",
                expand=False,
                border_style="blue"
            )
            self.console.print(panel)

    def _display_initialization(self):
        """Internal helper to display initialization info as requested."""
        table = Table(show_header=False, box=None)
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Vocabulary Size", f"{self.vocab_size:,}")
        table.add_row("Embedding Dimension", f"{self.embed_dim:,}")
        table.add_row("Embedding Matrix Shape", f"[{self.vocab_size}, {self.embed_dim}]")
        table.add_row("Parameter Count", f"{self.param_count:,}")

        if getattr(config, 'VERBOSE_INIT', True):
            panel = Panel(
                table,
                title="[bold blue]TOKEN EMBEDDING INITIALIZED[/bold blue]",
                expand=False,
                border_style="blue"
            )
            self.console.print(panel)
