import torch
import torch.nn as nn
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

import sys
from pathlib import Path
# Add project root to sys.path
sys.path.append(str(Path(__file__).parent.parent))
import config
from model.token_embedding import TokenEmbedding
from model.positional_embedding import PositionalEmbedding

class GPTInputEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        
        # 3. Initialize embeddings
        self.token_embedding = TokenEmbedding()
        self.positional_embedding = PositionalEmbedding()
        
        # Calculate parameters
        self.token_params = self.token_embedding.param_count
        self.pos_params = self.positional_embedding.param_count
        self.total_params = self.token_params + self.pos_params
        
        self.console = Console()
        self._display_initialization()

    def forward(self, x):
        """
        Combine Token Embedding and Positional Embedding.
        Input: [BATCH_SIZE, BLOCK_SIZE]
        Output: [BATCH_SIZE, BLOCK_SIZE, EMBED_DIM]
        """
        # Step 1: Token embeddings
        token_embeddings = self.token_embedding(x)
        
        # Step 2: Positional embeddings
        position_embeddings = self.positional_embedding(x)
        
        # Step 3: Combine
        gpt_input = token_embeddings + position_embeddings
        
        return gpt_input

    def show_model_info(self):
        """Displays parameter counts and output shape info."""
        table = Table(show_header=False, box=None)
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Token Embedding Parameters", f"{self.token_params:,}")
        table.add_row("Positional Embedding Parameters", f"{self.pos_params:,}")
        table.add_row("Total Parameters", f"{self.total_params:,}")
        table.add_row("Output Shape", f"[B, T, {config.EMBED_DIM}]")

        if getattr(config, 'VERBOSE_INIT', True):
            panel = Panel(
                table,
                title="[bold yellow]GPT INPUT EMBEDDING INFO[/bold yellow]",
                expand=False,
                border_style="yellow"
            )
            self.console.print(panel)

    def _display_initialization(self):
        """Internal helper to display initialization info as requested."""
        table = Table(show_header=False, box=None)
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Token Embedding Parameters", f"{self.token_params:,}")
        table.add_row("Positional Embedding Parameters", f"{self.pos_params:,}")
        table.add_row("Total Parameters", f"{self.total_params:,}")
        table.add_row("Output Dimension", f"{config.EMBED_DIM}")

        if getattr(config, 'VERBOSE_INIT', True):
            panel = Panel(
                table,
                title="[bold blue]GPT INPUT EMBEDDING INITIALIZED[/bold blue]",
                expand=False,
                border_style="blue"
            )
            self.console.print(panel)
