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

class PositionalEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.max_positions = config.BLOCK_SIZE
        self.embed_dim = config.EMBED_DIM
        
        # Create positional embedding layer
        self.embedding = nn.Embedding(self.max_positions, self.embed_dim)
        
        # Calculate parameter count
        self.param_count = self.max_positions * self.embed_dim
        
        self.console = Console()
        self._display_initialization()

    def forward(self, x):
        """
        Create learnable positional embeddings.
        Input: [BATCH_SIZE, BLOCK_SIZE] of token IDs
        Output: [BATCH_SIZE, BLOCK_SIZE, EMBED_DIM] of positional embeddings
        """
        B, T = x.size()
        
        # Generate position IDs: [0, 1, ..., T-1]
        position_ids = torch.arange(0, T, dtype=torch.long, device=x.device)
        
        # Expand across batch dimension: [B, T]
        position_ids = position_ids.unsqueeze(0).expand(B, T)
        
        # Pass through embedding layer: [B, T, EMBED_DIM]
        return self.embedding(position_ids)

    def show_embedding_info(self):
        """Displays maximum positions, embedding dimension, parameters, and matrix shape info."""
        table = Table(show_header=False, box=None)
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Maximum Positions", f"{self.max_positions:,}")
        table.add_row("Embedding Dimension", f"{self.embed_dim:,}")
        table.add_row("Parameter Count", f"{self.param_count:,}")
        table.add_row("Embedding Matrix Shape", f"[{self.max_positions}, {self.embed_dim}]")

        if getattr(config, 'VERBOSE_INIT', True):
            panel = Panel(
                table,
                title="[bold blue]POSITIONAL EMBEDDING DASHBOARD[/bold blue]",
                expand=False,
                border_style="blue"
            )
            self.console.print(panel)

    def _display_initialization(self):
        """Internal helper to display initialization info as requested."""
        table = Table(show_header=False, box=None)
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Maximum Positions", f"{self.max_positions:,}")
        table.add_row("Embedding Dimension", f"{self.embed_dim:,}")
        table.add_row("Embedding Matrix Shape", f"[{self.max_positions}, {self.embed_dim}]")
        table.add_row("Parameter Count", f"{self.param_count:,}")

        if getattr(config, 'VERBOSE_INIT', True):
            panel = Panel(
                table,
                title="[bold blue]POSITIONAL EMBEDDING INITIALIZED[/bold blue]",
                expand=False,
                border_style="blue"
            )
            self.console.print(panel)
