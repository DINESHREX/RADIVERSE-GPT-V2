import torch
import torch.nn as nn
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
import config
from model.gpt_input_embedding import GPTInputEmbedding
from model.transformer_block import TransformerBlock

class RadiverseGPT(nn.Module):
    def __init__(self, verbose=None):
        super().__init__()
        self.vocab_size = config.VOCAB_SIZE
        self.embed_dim = config.EMBED_DIM
        self.num_layers = config.NUM_LAYERS
        self.num_heads = config.NUM_HEADS
        self.head_dim = config.HEAD_DIM
        self.block_size = config.BLOCK_SIZE

        # Modules
        self.embedding = GPTInputEmbedding()
        self.blocks = nn.ModuleList([TransformerBlock() for _ in range(self.num_layers)])
        self.final_ln = nn.LayerNorm(self.embed_dim)
        self.lm_head = nn.Linear(self.embed_dim, self.vocab_size, bias=False)

        self.console = Console()
        
        self.verbose = verbose if verbose is not None else getattr(config, 'VERBOSE_INIT', True)
        self._display_initialization()

    def forward(self, input_ids):
        # [B, T] -> [B, T, EMBED_DIM]
        x = self.embedding(input_ids)
        
        # Pass through all 12 blocks
        for block in self.blocks:
            x = block(x)
            
        # Final LayerNorm
        x = self.final_ln(x)
        
        # LM Head -> [B, T, VOCAB_SIZE]
        logits = self.lm_head(x)
        
        return logits

    def _display_initialization(self):
        # Parameter Calculation
        embed_params = sum(p.numel() for p in self.embedding.parameters())
        single_block_params = sum(p.numel() for p in self.blocks[0].parameters())
        total_transformer_params = single_block_params * self.num_layers
        final_ln_params = sum(p.numel() for p in self.final_ln.parameters())
        lm_head_params = sum(p.numel() for p in self.lm_head.parameters())
        total_model_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        # Parameter Report
        param_table = Table(show_header=False, box=None)
        param_table.add_column("Property", style="cyan")
        param_table.add_column("Value", style="green")

        param_table.add_row("Embedding Parameters", f"{embed_params:,}")
        param_table.add_row("Single Transformer Block Parameters", f"{single_block_params:,}")
        param_table.add_row("Total Transformer Parameters", f"{total_transformer_params:,}")
        param_table.add_row("Final LayerNorm Parameters", f"{final_ln_params:,}")
        param_table.add_row("LM Head Parameters", f"{lm_head_params:,}")
        param_table.add_row("Total Model Parameters", f"{total_model_params:,}")

        if self.verbose:
            param_panel = Panel(
                param_table,
                title="[bold blue]PARAMETER REPORT[/bold blue]",
                expand=False,
                border_style="blue"
            )
            self.console.print(param_panel)

        # Model Summary
        summary_table = Table(show_header=False, box=None)
        summary_table.add_column("Property", style="cyan")
        summary_table.add_column("Value", style="magenta")

        summary_table.add_row("Vocabulary Size", f"{self.vocab_size:,}")
        summary_table.add_row("Embedding Dimension", f"{self.embed_dim:,}")
        summary_table.add_row("Number of Layers", f"{self.num_layers:,}")
        summary_table.add_row("Number of Heads", f"{self.num_heads:,}")
        summary_table.add_row("Head Dimension", f"{self.head_dim:,}")
        summary_table.add_row("Block Size", f"{self.block_size:,}")
        summary_table.add_row("Total Parameters", f"{total_model_params:,}")

        summary_panel = Panel(
            summary_table,
            title="[bold blue]MODEL SUMMARY[/bold blue]",
            expand=False,
            border_style="blue"
        )
        self.console.print(summary_panel)
