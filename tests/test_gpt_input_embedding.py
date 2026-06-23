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
from model.gpt_input_embedding import GPTInputEmbedding

def run_diagnostics():
    console = Console()
    console.print("\n[bold green]Starting GPT Input Embedding Diagnostics...[/bold green]\n")

    # 1. Load train dataset & 2. Get one batch
    loader = GPTDataLoader(split="train")
    x, y = loader.get_batch()

    # 3. Create GPTInputEmbedding and move to device
    gpt_input_layer = GPTInputEmbedding().to(config.DEVICE)

    # 4. Measure forward pass time & Pass input through layer
    start_time = time.time()
    
    # Synchronize before if CUDA
    if config.DEVICE.type == "cuda":
        torch.cuda.synchronize()
        
    output = gpt_input_layer(x)
    
    # Synchronize after if CUDA
    if config.DEVICE.type == "cuda":
        torch.cuda.synchronize()
        
    end_time = time.time()
    forward_time_ms = (end_time - start_time) * 1000

    # Calculate expected shapes
    expected_shape = list(x.shape) + [config.EMBED_DIM]
    token_shape = list(gpt_input_layer.token_embedding(x).shape)
    pos_shape = list(gpt_input_layer.positional_embedding(x).shape)

    # TERMINAL DASHBOARD
    test_table = Table(show_header=False, box=None)
    test_table.add_column("Metric", style="cyan")
    test_table.add_column("Value", style="magenta")

    test_table.add_row("Input Shape", str(list(x.shape)))
    test_table.add_row("Token Embedding Shape", str(token_shape))
    test_table.add_row("Positional Embedding Shape", str(pos_shape))
    test_table.add_row("Final Output Shape", str(list(output.shape)))
    test_table.add_row("Expected Output Shape", str(expected_shape))
    test_table.add_row("Parameter Count", f"{gpt_input_layer.total_params:,}")
    test_table.add_row("Forward Pass Time", f"{forward_time_ms:.3f} ms")

    test_panel = Panel(
        test_table,
        title="[bold yellow]GPT INPUT EMBEDDING TEST[/bold yellow]",
        expand=False,
        border_style="yellow"
    )
    console.print("\n")
    console.print(test_panel)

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
    assert list(x.shape) == [config.BATCH_SIZE, config.BLOCK_SIZE], f"Input shape {list(x.shape)} is incorrect"
    assert list(output.shape) == expected_shape, f"Output shape {list(output.shape)} is incorrect"
    assert output.device.type == config.DEVICE.type, f"Device placement incorrect: {output.device} != {config.DEVICE}"
    
    expected_total_params = (config.VOCAB_SIZE * config.EMBED_DIM) + (config.BLOCK_SIZE * config.EMBED_DIM)
    assert gpt_input_layer.total_params == expected_total_params, f"Parameter count incorrect: {gpt_input_layer.total_params} != {expected_total_params}"
    
    # Verify addition operation successful
    manual_addition = gpt_input_layer.token_embedding(x) + gpt_input_layer.positional_embedding(x)
    assert torch.allclose(output, manual_addition), "Addition Operation Failed: Final output does not match manually added embeddings."
    
    assert list(manual_addition.shape) == expected_shape, "Shape mismatch detected during addition validation."

    # SUCCESS MESSAGE
    success_panel = Panel(
        "[bold green]All checks successful.[/bold green]",
        title="[bold green]GPT INPUT EMBEDDING TEST PASSED[/bold green]",
        expand=False,
        border_style="green"
    )
    console.print("\n")
    console.print(success_panel)

if __name__ == "__main__":
    run_diagnostics()
