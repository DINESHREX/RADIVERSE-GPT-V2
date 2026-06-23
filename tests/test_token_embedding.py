import sys
import time
import psutil
import torch
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

# Add project root to sys.path to import modules
sys.path.append(str(Path(__file__).parent.parent))
import config
from data.dataloader import GPTDataLoader
from model.token_embedding import TokenEmbedding

def run_diagnostics():
    console = Console()
    console.print("\n[bold green]Starting Token Embedding Diagnostics...[/bold green]\n")

    # 1. Load train split & Get one batch
    loader = GPTDataLoader(split="train")
    x, y = loader.get_batch()

    # 2. Create TokenEmbedding and move to device
    embed_layer = TokenEmbedding().to(config.DEVICE)

    # 3. Measure forward pass time
    start_time = time.time()
    
    # Synchronize before if CUDA
    if config.DEVICE.type == "cuda":
        torch.cuda.synchronize()
        
    embeddings = embed_layer(x)
    
    # Synchronize after if CUDA
    if config.DEVICE.type == "cuda":
        torch.cuda.synchronize()
        
    end_time = time.time()
    forward_time_ms = (end_time - start_time) * 1000

    # Calculate expected shape
    expected_shape = list(x.shape) + [config.EMBED_DIM]

    # 4. Display TOKEN EMBEDDING TEST Dashboard
    test_table = Table(show_header=False, box=None)
    test_table.add_column("Metric", style="cyan")
    test_table.add_column("Value", style="magenta")

    test_table.add_row("Input Shape", str(list(x.shape)))
    test_table.add_row("Output Shape", str(list(embeddings.shape)))
    test_table.add_row("Expected Shape", str(expected_shape))
    test_table.add_row("Embedding Matrix Shape", f"[{config.VOCAB_SIZE}, {config.EMBED_DIM}]")
    test_table.add_row("Parameter Count", f"{embed_layer.param_count:,}")
    test_table.add_row("Forward Pass Time", f"{forward_time_ms:.3f} ms")

    test_panel = Panel(
        test_table,
        title="[bold yellow]TOKEN EMBEDDING TEST[/bold yellow]",
        expand=False,
        border_style="yellow"
    )
    console.print("\n")
    console.print(test_panel)

    # 5. Display Memory Monitoring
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

    # 6. Validation Checks
    assert x.dtype == torch.long, f"Input tensor is not torch.long, got {x.dtype}"
    assert embeddings.dtype == torch.float32, f"Output tensor is not float32, got {embeddings.dtype}"
    assert list(x.shape) == [config.BATCH_SIZE, config.BLOCK_SIZE], f"Input shape {list(x.shape)} is incorrect"
    assert list(embeddings.shape) == expected_shape, f"Output shape {list(embeddings.shape)} is incorrect"
    assert embeddings.device.type == config.DEVICE.type, f"Device placement incorrect: {embeddings.device} != {config.DEVICE}"
    assert embed_layer.param_count == config.VOCAB_SIZE * config.EMBED_DIM, "Parameter count incorrect"

    # 7. Success Message
    success_panel = Panel(
        "[bold green]All checks successful.[/bold green]",
        title="[bold green]TOKEN EMBEDDING TEST PASSED[/bold green]",
        expand=False,
        border_style="green"
    )
    console.print("\n")
    console.print(success_panel)

if __name__ == "__main__":
    run_diagnostics()
