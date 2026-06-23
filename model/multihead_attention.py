import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

import sys
from pathlib import Path
# Add project root to sys.path
sys.path.append(str(Path(__file__).parent.parent))
import config
from model.causal_mask import CausalMask

class MultiHeadSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_dim = config.EMBED_DIM
        self.num_heads = config.NUM_HEADS
        self.head_dim = config.HEAD_DIM
        
        # HEAD CONFIGURATION Verification
        if self.embed_dim != self.num_heads * self.head_dim:
            raise ValueError(f"EMBED_DIM ({self.embed_dim}) must equal NUM_HEADS ({self.num_heads}) * HEAD_DIM ({self.head_dim})")
            
        # LAYERS
        self.query = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.key = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.value = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.proj = nn.Linear(self.embed_dim, self.embed_dim)
        
        self.causal_mask = CausalMask()
        
        # PARAMETER COUNT
        self.param_count = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        self.console = Console()
        self._display_initialization()

    def forward(self, x, return_intermediates=False):
        """
        Input Shape: [B, T, EMBED_DIM]
        """
        B, T, C = x.size()
        
        # STEP 1: GENERATE Q K V
        q = self.query(x) # [B, T, EMBED_DIM]
        k = self.key(x)   # [B, T, EMBED_DIM]
        v = self.value(x) # [B, T, EMBED_DIM]
        
        # STEP 2: SPLIT HEADS
        # Convert [B, T, EMBED_DIM] into [B, NUM_HEADS, T, HEAD_DIM]
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # STEP 3: ATTENTION SCORES
        # [B, NUM_HEADS, T, HEAD_DIM] @ [B, NUM_HEADS, HEAD_DIM, T] -> [B, NUM_HEADS, T, T]
        scores = q @ k.transpose(-2, -1)
        
        # STEP 4: SCALE
        scores = scores / math.sqrt(self.head_dim)
        
        # STEP 5: APPLY CAUSAL MASK
        # Mask future tokens with -inf
        mask = self.causal_mask(T)
        scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # STEP 6: SOFTMAX
        attention_weights = F.softmax(scores, dim=-1)
        
        # STEP 7: ATTENTION OUTPUT
        # [B, NUM_HEADS, T, T] @ [B, NUM_HEADS, T, HEAD_DIM] -> [B, NUM_HEADS, T, HEAD_DIM]
        context = attention_weights @ v
        
        # STEP 8: MERGE HEADS
        # Convert [B, NUM_HEADS, T, HEAD_DIM] into [B, T, EMBED_DIM]
        merged_context = context.transpose(1, 2).contiguous().view(B, T, C)
        
        # STEP 9: OUTPUT PROJECTION
        output = self.proj(merged_context)
        
        # Optional return for diagnostic tests
        if return_intermediates:
            intermediates = {
                'q': q, 'k': k, 'v': v, 
                'scores': scores, 'attention_weights': attention_weights,
                'context': context, 'merged_context': merged_context
            }
            return output, intermediates
            
        return output

    def _display_initialization(self):
        """INITIALIZATION DASHBOARD"""
        table = Table(show_header=False, box=None)
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Embedding Dimension", f"{self.embed_dim:,}")
        table.add_row("Number of Heads", f"{self.num_heads:,}")
        table.add_row("Head Dimension", f"{self.head_dim:,}")
        table.add_row("Parameter Count", f"{self.param_count:,}")

        if getattr(config, 'VERBOSE_INIT', True):
            panel = Panel(
                table,
                title="[bold blue]MULTI-HEAD ATTENTION INITIALIZED[/bold blue]",
                expand=False,
                border_style="blue"
            )
            self.console.print(panel)
