import sys
import time
import torch
from pathlib import Path
from rich.console import Console
from rich.panel import Panel

# Add project root to sys.path
sys.path.append(str(Path(__file__).parent.parent))
import config
from data.dataloader import GPTDataLoader
from model.radiverse_gpt import RadiverseGPT
from training.trainer import Trainer

def run_benchmark(mode_name, use_gc, use_compile, steps=10):
    console = Console()
    console.print(f"\n[bold cyan]Running Benchmark: {mode_name}[/bold cyan]")
    
    # Temporarily override config for benchmark
    config.USE_GRADIENT_CHECKPOINTING = use_gc
    config.USE_TORCH_COMPILE = use_compile
    
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    train_loader = GPTDataLoader(split="train")
    model = RadiverseGPT(verbose=False).to(config.DEVICE)
    
    if use_compile and int(torch.__version__.split('.')[0]) >= 2:
        model = torch.compile(model)
        
    trainer = Trainer(model, train_loader, None) # No val loader needed for benchmark
    
    # Warmup
    try:
        trainer.train_step()
    except Exception as e:
        console.print(f"[bold red]Warmup Failed: {str(e)}[/bold red]")
        return None
        
    torch.cuda.synchronize()
    start_time = time.time()
    
    total_tokens = 0
    for i in range(steps):
        stats = trainer.train_step()
        total_tokens += config.BATCH_SIZE * config.BLOCK_SIZE * config.GRADIENT_ACCUMULATION_STEPS
        
    torch.cuda.synchronize()
    end_time = time.time()
    
    duration = end_time - start_time
    avg_step_time = duration / steps
    tokens_per_sec = total_tokens / duration
    
    gpu_alloc = torch.cuda.memory_allocated() / (1024**2)
    gpu_res = torch.cuda.memory_reserved() / (1024**2)
    peak_gpu = torch.cuda.max_memory_allocated() / (1024**2)
    
    eta_estimate = (config.MAX_STEPS * avg_step_time) / 3600 # hours
    
    return {
        'mode': mode_name,
        'tokens_per_sec': tokens_per_sec,
        'gpu_res': gpu_res,
        'gpu_alloc': gpu_alloc,
        'peak_gpu': peak_gpu,
        'step_time': avg_step_time,
        'eta_hours': eta_estimate
    }

def main():
    console = Console()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    console.print("[bold magenta]Starting Performance Benchmark...[/bold magenta]")
    
    res_a = run_benchmark("Mode A (TF32=ON, GC=OFF, Compile=OFF)", use_gc=False, use_compile=False)
    res_b = run_benchmark("Mode B (TF32=ON, GC=ON, Compile=OFF)", use_gc=True, use_compile=False)
    
    if not res_a or not res_b:
        console.print("[bold red]Benchmark Failed to Complete.[/bold red]")
        return
        
    speed_improvement = ((res_b['tokens_per_sec'] - res_a['tokens_per_sec']) / res_a['tokens_per_sec']) * 100
    vram_reduction = ((res_a['gpu_res'] - res_b['gpu_res']) / res_a['gpu_res']) * 100
    
    panel = Panel(
        f"[bold blue]Mode A[/bold blue]\n"
        f"Tokens/sec: {res_a['tokens_per_sec']:.2f}\n"
        f"VRAM Reserved: {res_a['gpu_res']:.2f} MB\n"
        f"ETA Estimate: {res_a['eta_hours']:.2f} hours\n"
        f"---\n"
        f"[bold blue]Mode B[/bold blue]\n"
        f"Tokens/sec: {res_b['tokens_per_sec']:.2f}\n"
        f"VRAM Reserved: {res_b['gpu_res']:.2f} MB\n"
        f"ETA Estimate: {res_b['eta_hours']:.2f} hours\n"
        f"---\n"
        f"[bold green]Improvement %:[/bold green] {speed_improvement:.2f}%\n"
        f"[bold green]VRAM Reduction %:[/bold green] {vram_reduction:.2f}%",
        title="[bold yellow]PERFORMANCE COMPARISON[/bold yellow]",
        expand=False, border_style="yellow"
    )
    console.print("\n")
    console.print(panel)

if __name__ == "__main__":
    main()
