import torch
import torch.nn as nn
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
import config
from model.multihead_attention import MultiHeadSelfAttention
from model.feed_forward import FeedForward

class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.EMBED_DIM)
        self.attn = MultiHeadSelfAttention()
        self.ln2 = nn.LayerNorm(config.EMBED_DIM)
        self.ffn = FeedForward()

        # Internals for debugging
        self.attention_output = None
        self.ffn_output = None
        self.input_shape = None
        self.output_shape = None

        self.console = Console()
        self._display_initialization()

    def _forward_impl(self, x):
        # Step 1 & 2: Attention and first residual
        attention_output = self.attn(self.ln1(x))
        x = x + attention_output

        # Step 3 & 4: FFN and second residual
        ffn_output = self.ffn(self.ln2(x))
        x = x + ffn_output
        return x

    def forward(self, x):
        self.input_shape = list(x.shape)

        if getattr(config, 'USE_GRADIENT_CHECKPOINTING', False) and self.training:
            x = torch.utils.checkpoint.checkpoint(self._forward_impl, x, use_reentrant=False)
        else:
            x = self._forward_impl(x)

        self.output_shape = list(x.shape)
        return x

    def _display_initialization(self):
        ln_params = sum(p.numel() for p in self.ln1.parameters()) + sum(p.numel() for p in self.ln2.parameters())
        attn_params = sum(p.numel() for p in self.attn.parameters())
        ffn_params = sum(p.numel() for p in self.ffn.parameters())
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        table = Table(show_header=False, box=None)
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("LayerNorm Parameters", f"{ln_params:,}")
        table.add_row("Attention Parameters", f"{attn_params:,}")
        table.add_row("FeedForward Parameters", f"{ffn_params:,}")
        table.add_row("Total Parameters", f"{total_params:,}")

        if getattr(config, 'VERBOSE_INIT', True):
            panel = Panel(
                table,
                title="[bold blue]Transformer Block Initialized[/bold blue]",
                expand=False,
                border_style="blue"
            )
            self.console.print(panel)
