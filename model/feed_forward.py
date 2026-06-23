import torch
import torch.nn as nn
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
import config

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_dim = config.EMBED_DIM
        self.ffn_dim = config.FFN_DIM
        
        self.net = nn.Sequential(
            nn.Linear(self.embed_dim, self.ffn_dim),
            nn.GELU(),
            nn.Linear(self.ffn_dim, self.embed_dim)
        )
        
        self.param_count = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        self.console = Console()
        self._display_initialization()

    def forward(self, x):
        return self.net(x)

    def _display_initialization(self):
        table = Table(show_header=False, box=None)
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Input Dimension", f"{self.embed_dim:,}")
        table.add_row("Hidden Dimension", f"{self.ffn_dim:,}")
        table.add_row("Output Dimension", f"{self.embed_dim:,}")
        table.add_row("Parameter Count", f"{self.param_count:,}")

        if getattr(config, 'VERBOSE_INIT', True):
            panel = Panel(
                table,
                title="[bold blue]Feed Forward Initialized[/bold blue]",
                expand=False,
                border_style="blue"
            )
            self.console.print(panel)
