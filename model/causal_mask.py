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

class CausalMask(nn.Module):
    def __init__(self):
        super().__init__()
        self.block_size = config.BLOCK_SIZE
        
        # Create and register the lower triangular mask
        # 1.0 indicates allowed attention, 0.0 indicates blocked (future) tokens
        mask = torch.tril(torch.ones(self.block_size, self.block_size))
        
        # Register as a buffer so it automatically moves to the correct device
        # but isn't considered a trainable parameter
        self.register_buffer('mask', mask)
        
        # Calculate statistics
        self.total_elements = self.block_size * self.block_size
        self.memory_usage_mb = (mask.element_size() * self.total_elements) / (1024 ** 2)
        
        self.console = Console()
        self._display_initialization()

    def forward(self, sequence_length):
        """
        Input: sequence_length (T)
        Return: mask[:T, :T]
        Output Shape: [T, T]
        """
        return self.mask[:sequence_length, :sequence_length]

    def show_mask_info(self):
        """Displays mask shape, elements, memory usage, and device."""
        table = Table(show_header=False, box=None)
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Mask Shape", f"[{self.block_size}, {self.block_size}]")
        table.add_row("Total Elements", f"{self.total_elements:,}")
        table.add_row("Memory Usage", f"{self.memory_usage_mb:.2f} MB")
        table.add_row("Device", str(self.mask.device))

        if getattr(config, 'VERBOSE_INIT', True):
            panel = Panel(
                table,
                title="[bold yellow]CAUSAL MASK INFO[/bold yellow]",
                expand=False,
                border_style="yellow"
            )
            self.console.print(panel)

    def _display_initialization(self):
        """Internal helper to display initialization info as requested."""
        table = Table(show_header=False, box=None)
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Block Size", f"{self.block_size:,}")
        table.add_row("Mask Shape", f"[{self.block_size}, {self.block_size}]")
        table.add_row("Total Elements", f"{self.total_elements:,}")
        table.add_row("Memory Usage", f"{self.memory_usage_mb:.2f} MB")

        if getattr(config, 'VERBOSE_INIT', True):
            panel = Panel(
                table,
                title="[bold blue]CAUSAL MASK INITIALIZED[/bold blue]",
                expand=False,
                border_style="blue"
            )
            self.console.print(panel)
