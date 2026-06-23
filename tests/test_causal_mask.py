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
from model.causal_mask import CausalMask

def run_diagnostics():
    console = Console()
    console.print("\n[bold green]Starting Causal Mask Diagnostics...[/bold green]\n")

    # 1. Create CausalMask and move to device
    mask_layer = CausalMask().to(config.DEVICE)

    # 2. Request mask for T = 16
    T = 16
    start_time = time.time()
    
    if config.DEVICE.type == "cuda":
        torch.cuda.synchronize()
        
    mask_16x16 = mask_layer(T)
    
    if config.DEVICE.type == "cuda":
        torch.cuda.synchronize()
        
    end_time = time.time()
    generation_time_ms = (end_time - start_time) * 1000

    # TERMINAL DASHBOARD
    test_table = Table(show_header=False, box=None)
    test_table.add_column("Metric", style="cyan")
    test_table.add_column("Value", style="magenta")

    test_table.add_row("Block Size", str(config.BLOCK_SIZE))
    test_table.add_row("Mask Shape", str(list(mask_16x16.shape)))
    test_table.add_row("Device", str(mask_16x16.device))
    test_table.add_row("Memory Usage", f"{mask_layer.memory_usage_mb:.2f} MB")
    test_table.add_row("Generation Time", f"{generation_time_ms:.3f} ms")

    test_panel = Panel(
        test_table,
        title="[bold yellow]CAUSAL MASK TEST[/bold yellow]",
        expand=False,
        border_style="yellow"
    )
    console.print("\n")
    console.print(test_panel)

    # MASK PREVIEW
    # Print the 16x16 section visually
    console.print("\n[bold magenta]MASK PREVIEW (16x16)[/bold magenta]")
    # Convert tensor to numpy for clean printing or just use tensor print
    # We will format it nicely
    preview_table = Table(show_header=False, box=None, padding=(0, 1))
    # We don't add column headers but add 16 columns
    for _ in range(T):
        preview_table.add_column(justify="center")
        
    for row in mask_16x16:
        str_row = [str(int(val.item())) for val in row]
        # Highlight 1s as green, 0s as red
        styled_row = [f"[green]{val}[/green]" if val == "1" else f"[red]{val}[/red]" for val in str_row]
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
    # Check Shape Correct
    assert list(mask_16x16.shape) == [T, T], "Shape incorrect"
    
    # Check Device Correct
    assert mask_16x16.device.type == config.DEVICE.type, "Device incorrect"
    
    # Verify Upper Triangle = 0, Lower Triangle = 1, Diagonal = 1
    # Lower triangle (including diagonal) should be 1
    lower_tri = torch.tril(torch.ones(T, T, device=config.DEVICE))
    assert torch.all(mask_16x16 == lower_tri), "Mask values are incorrect. Lower triangle must be 1, upper must be 0."
    
    # Specifically check diagonal and strict upper triangle
    assert torch.all(torch.diag(mask_16x16) == 1), "Diagonal must be 1"
    
    upper_tri = torch.triu(mask_16x16, diagonal=1)
    assert torch.all(upper_tri == 0), "Strict upper triangle must be 0 (future tokens blocked)"

    # SUCCESS MESSAGE
    success_panel = Panel(
        "[bold green]All checks successful.[/bold green]",
        title="[bold green]CAUSAL MASK TEST PASSED[/bold green]",
        expand=False,
        border_style="green"
    )
    console.print("\n")
    console.print(success_panel)

if __name__ == "__main__":
    run_diagnostics()
