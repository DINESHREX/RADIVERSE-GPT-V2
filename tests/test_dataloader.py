import sys
import time
import torch
from pathlib import Path
from tqdm import tqdm
from rich.console import Console
from rich.panel import Panel

# Add project root to sys.path to import config and dataloader
sys.path.append(str(Path(__file__).parent.parent))
from data.dataloader import GPTDataLoader

def run_diagnostics():
    console = Console()
    console.print("\n[bold green]Starting Dataloader Diagnostics...[/bold green]\n")

    # 1. Load train dataset & 2. Print dataset statistics (auto-printed in init)
    loader = GPTDataLoader(split="train")
    
    # 3. Fetch one batch & 4. Measure batch extraction speed
    console.print("\n[bold blue]Fetching Batch...[/bold blue]")
    start_time = time.time()
    
    # Wrap in tqdm to display progress bar as requested
    for _ in tqdm(range(1), desc="Fetching Batch", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}"):
        x, y = loader.get_batch()
        if x.device.type == 'cuda':
            torch.cuda.synchronize()
            
    end_time = time.time()
    fetch_time_ms = (end_time - start_time) * 1000

    # Print timing
    console.print(f"\n[bold yellow]Batch Fetch Time:[/bold yellow]\n{fetch_time_ms:.2f} ms\n")

    # 5. Print Shapes and Tokens Per Batch
    loader.show_batch_info()
    console.print(f"[bold cyan]Input Shape:[/bold cyan] {list(x.shape)}")
    console.print(f"[bold cyan]Target Shape:[/bold cyan] {list(y.shape)}\n")

    # 6. Print first 10 tokens
    console.print("[bold magenta]First 10 tokens from x[0]:[/bold magenta]", x[0][:10].tolist())
    console.print("[bold magenta]First 10 tokens from y[0]:[/bold magenta]", y[0][:10].tolist(), "\n")

    # 7. Validate correctness
    assert x.shape == (loader.batch_size, loader.block_size), "x shape mismatch"
    assert y.shape == (loader.batch_size, loader.block_size), "y shape mismatch"
    assert x.device.type == loader.device.type, f"x device mismatch: {x.device} != {loader.device}"
    assert y.device.type == loader.device.type, f"y device mismatch: {y.device} != {loader.device}"
    assert x.dtype == torch.long, "x type is not torch.long"
    assert y.dtype == torch.long, "y type is not torch.long"

    # Display Memory Stats
    loader.show_memory_usage()

    # 8. Print SUCCESS
    panel = Panel(
        "[bold green]All tests passed successfully![/bold green]",
        title="[bold green]DATALOADER TEST PASSED[/bold green]",
        expand=False,
        border_style="green"
    )
    console.print("\n")
    console.print(panel)

if __name__ == "__main__":
    run_diagnostics()
