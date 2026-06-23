import sys
import time
import psutil
import torch
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

# Add project root to sys.path
sys.path.append(str(Path(__file__).parent.parent))
import config
from data.dataloader import GPTDataLoader
from model.gpt_input_embedding import GPTInputEmbedding
from model.multihead_attention import MultiHeadSelfAttention

def run_diagnostics():
    console = Console()
    console.print("\n[bold green]Starting Multi-Head Attention Diagnostics...[/bold green]\n")

    # 1. Load train dataset & 2. Get one batch
    loader = GPTDataLoader(split="train")
    x_raw, _ = loader.get_batch()

    # IMPORTANT TESTING REQUIREMENT
    TEST_SEQUENCE_LENGTH = 128
    
    console.print(f"[bold yellow]Production Block Size:[/bold yellow] {config.BLOCK_SIZE}")
    console.print(f"[bold yellow]Test Sequence Length:[/bold yellow] {TEST_SEQUENCE_LENGTH}")
    console.print("[bold red]Testing uses reduced sequence length only.\nTraining remains at BLOCK_SIZE = 2048.[/bold red]\n")
    
    x_reduced = x_raw[:, :TEST_SEQUENCE_LENGTH]

    # 3. Pass through GPTInputEmbedding
    embed_layer = GPTInputEmbedding().to(config.DEVICE)
    x_embedded = embed_layer(x_reduced)
    
    # Instantiate Attention
    attn_layer = MultiHeadSelfAttention().to(config.DEVICE)
    
    # 4. Pass through MultiHeadSelfAttention
    start_time = time.time()
    if config.DEVICE.type == "cuda":
        torch.cuda.synchronize()
        
    # We use return_intermediates=True strictly for validation checks and printing shapes
    output, intermediates = attn_layer(x_embedded, return_intermediates=True)
    
    if config.DEVICE.type == "cuda":
        torch.cuda.synchronize()
        
    end_time = time.time()
    forward_time_ms = (end_time - start_time) * 1000

    q = intermediates['q']
    k = intermediates['k']
    v = intermediates['v']
    scores = intermediates['scores']
    context = intermediates['context']
    weights = intermediates['attention_weights']

    # TERMINAL DASHBOARD
    test_table = Table(show_header=False, box=None)
    test_table.add_column("Metric", style="cyan")
    test_table.add_column("Value", style="magenta")

    test_table.add_row("Input Shape", str(list(x_embedded.shape)))
    test_table.add_row("Q Shape", str(list(q.shape)))
    test_table.add_row("K Shape", str(list(k.shape)))
    test_table.add_row("V Shape", str(list(v.shape)))
    test_table.add_row("Scores Shape", str(list(scores.shape)))
    test_table.add_row("Context Shape", str(list(context.shape)))
    test_table.add_row("Output Shape", str(list(output.shape)))
    test_table.add_row("Parameter Count", f"{attn_layer.param_count:,}")
    test_table.add_row("Forward Pass Time", f"{forward_time_ms:.3f} ms")

    test_panel = Panel(
        test_table,
        title="[bold yellow]MULTI-HEAD ATTENTION TEST[/bold yellow]",
        expand=False,
        border_style="yellow"
    )
    console.print(test_panel)

    # ATTENTION VISUALIZATION (8x8)
    console.print("\n[bold magenta]ATTENTION MATRIX PREVIEW (First Head, 8x8)[/bold magenta]")
    
    preview_weights = weights[0, 0, :8, :8]
    preview_table = Table(show_header=False, box=None, padding=(0, 1))
    
    for _ in range(8):
        preview_table.add_column(justify="right")
        
    for row in preview_weights:
        str_row = [f"{val.item():.4f}" for val in row]
        # Dim zeros (blocked tokens) for visual clarity
        styled_row = [f"[dim]{val}[/dim]" if float(val) == 0.0 else f"[green]{val}[/green]" for val in str_row]
        preview_table.add_row(*styled_row)
        
    console.print(preview_table)

    # MEMORY MONITORING
    mem_table = Table(title="[bold red]MEMORY MONITORING[/bold red]", show_header=True, header_style="bold magenta")
    mem_table.add_column("Metric", style="cyan")
    mem_table.add_column("Value", justify="right")

    if config.DEVICE.type == "cuda":
        gpu_allocated = torch.cuda.memory_allocated(config.DEVICE) / (1024 ** 2)
        gpu_reserved = torch.cuda.memory_reserved(config.DEVICE) / (1024 ** 2)
        mem_table.add_row("GPU Memory Allocated", f"{gpu_allocated:.2f} MB")
        mem_table.add_row("GPU Memory Reserved", f"{gpu_reserved:.2f} MB")
    else:
        mem_table.add_row("GPU Memory Allocated", "N/A (CPU)")
        mem_table.add_row("GPU Memory Reserved", "N/A (CPU)")
        
    cpu_mem = psutil.virtual_memory().percent
    mem_table.add_row("CPU Memory Usage", f"{cpu_mem}%")
    console.print("\n")
    console.print(mem_table)

    # VALIDATION CHECKS
    B, T, C = x_embedded.size()
    H = config.NUM_HEADS
    HD = config.HEAD_DIM
    
    assert list(q.shape) == [B, H, T, HD], "Q Shape Incorrect"
    assert list(k.shape) == [B, H, T, HD], "K Shape Incorrect"
    assert list(v.shape) == [B, H, T, HD], "V Shape Incorrect"
    assert list(scores.shape) == [B, H, T, T], "Attention Scores Shape Incorrect"
    assert list(context.shape) == [B, H, T, HD], "Context Shape Incorrect"
    assert list(output.shape) == [B, T, C], "Output Projection Shape Incorrect"
    
    # Softmax Applied (Sums to 1)
    # Check across last dimension
    assert torch.allclose(weights.sum(dim=-1), torch.ones(B, H, T, device=config.DEVICE)), "Softmax applied incorrectly (weights do not sum to 1)"
    
    # Causal Mask Applied (Upper triangle is 0)
    upper_tri = torch.triu(weights[0, 0], diagonal=1)
    assert torch.all(upper_tri == 0), "Causal mask applied incorrectly (future tokens have non-zero attention)"

    # SUCCESS MESSAGE
    success_panel = Panel(
        "[bold green]All checks successful.[/bold green]",
        title="[bold green]MULTI-HEAD ATTENTION TEST PASSED[/bold green]",
        expand=False,
        border_style="green"
    )
    console.print("\n")
    console.print(success_panel)

if __name__ == "__main__":
    run_diagnostics()
