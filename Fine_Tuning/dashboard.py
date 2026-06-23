from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.align import Align
from rich.text import Text

def make_header():
    return Panel(Align.center(Text("RADIVERSE GPT V2\nINSTRUCTION TUNING", style="bold cyan")), border_style="blue")

def make_training_metrics(stats):
    table = Table(box=None, expand=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")
    
    table.add_row("Epoch", f"{stats.get('epoch', 1)} / {stats.get('total_epochs', 1)}")
    table.add_row("Step", f"{stats.get('step', 0)} / {stats.get('total_steps', 100)}")
    table.add_row("Progress %", f"{stats.get('progress', 0.0):.1f}%")
    table.add_row("ETA", stats.get('eta', "00:00:00"))
    table.add_row("Current Loss", f"{stats.get('current_loss', 0.0):.4f}")
    table.add_row("Running Avg Loss", f"{stats.get('running_loss', 0.0):.4f}")
    
    val_loss = stats.get('val_loss')
    table.add_row("Validation Loss", f"{val_loss:.4f}" if val_loss else "N/A")
    
    best_val_loss = stats.get('best_val_loss')
    table.add_row("Best Validation Loss", f"{best_val_loss:.4f}" if best_val_loss and best_val_loss != float('inf') else "N/A")
    
    perplexity = stats.get('perplexity')
    table.add_row("Perplexity", f"{perplexity:.2f}" if perplexity else "N/A")
    
    table.add_row("Learning Rate", f"{stats.get('lr', 0.0):.2e}")
    table.add_row("Gradient Norm", f"{stats.get('grad_norm', 0.0):.4f}")
    table.add_row("Tokens/sec", f"{stats.get('tokens_sec', 0.0):.1f}")
    table.add_row("Total Tokens", str(stats.get('total_tokens', 0)))
    
    return Panel(table, title="[bold white]Training Metrics[/bold white]", border_style="green")

def make_gpu_panel(gpu_stats):
    table = Table(box=None, expand=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")
    
    res = gpu_stats.get('reserved', 0.0)
    table.add_row("GPU Allocated", f"{gpu_stats.get('allocated', 0.0):.1f} MB")
    table.add_row("GPU Reserved", f"{res:.1f} MB")
    table.add_row("Peak GPU Usage", f"{gpu_stats.get('peak', 0.0):.1f} MB")
    table.add_row("Model Memory", f"{gpu_stats.get('model_mem', 0.0):.1f} MB")
    table.add_row("Optimizer Memory", f"{gpu_stats.get('opt_mem', 0.0):.1f} MB")
    table.add_row("CPU Usage %", f"{gpu_stats.get('cpu_usage', 0.0):.1f}%")
    
    if res > 5500:
        table.add_row("VRAM Status", "[bold red]WARNING: HIGH VRAM USAGE[/bold red]")
    else:
        table.add_row("VRAM Status", "[bold green]SAFE[/bold green]")
        
    return Panel(table, title="[bold white]GPU / Memory Status[/bold white]", border_style="yellow")

def make_checkpoint_panel(ckpt_stats):
    table = Table(box=None, expand=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")
    table.add_row("Latest Checkpoint", ckpt_stats.get('latest_ckpt', 'None'))
    table.add_row("Checkpoint Save Status", ckpt_stats.get('save_status', 'Pending'))
    table.add_row("Best Model Status", ckpt_stats.get('best_status', 'Pending'))
    table.add_row("Resume Status", ckpt_stats.get('resume_status', 'Fresh Start'))
    table.add_row("Validation Status", ckpt_stats.get('val_status', 'Pending'))
    table.add_row("Last Save Time", ckpt_stats.get('last_save', 'N/A'))
    
    return Panel(table, title="[bold white]Checkpoint Panel[/bold white]", border_style="magenta")

def make_status_panel(state):
    color = "green"
    if state == "VALIDATING": color = "yellow"
    if state == "SAVING CHECKPOINT": color = "cyan"
    if state == "COMPLETED": color = "magenta"
    
    return Panel(Align.center(Text(state, style=f"bold {color}")), title="[bold white]Status[/bold white]", border_style="blue")

def build_dashboard_layout(stats, gpu_stats, ckpt_stats, state):
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=5),
        Layout(name="main")
    )
    layout["header"].update(make_header())
    
    layout["main"].split_row(
        Layout(name="left", ratio=1),
        Layout(name="right", ratio=1)
    )
    
    layout["left"].update(make_training_metrics(stats))
    
    layout["right"].split_column(
        Layout(name="gpu", ratio=1),
        Layout(name="ckpt", ratio=1),
        Layout(name="status", size=5)
    )
    
    layout["right"]["gpu"].update(make_gpu_panel(gpu_stats))
    layout["right"]["ckpt"].update(make_checkpoint_panel(ckpt_stats))
    layout["right"]["status"].update(make_status_panel(state))
    
    return layout

def print_new_best_model(prev_loss, curr_loss, path):
    table = Table(show_header=False, box=None)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")
    table.add_row("Previous Validation Loss", f"{prev_loss:.4f}")
    table.add_row("Current Validation Loss", f"{curr_loss:.4f}")
    table.add_row("Improvement", f"{prev_loss - curr_loss:.4f}")
    table.add_row("Checkpoint Path", str(path))
    
    panel = Panel(
        Align.center(table),
        title="[bold blink green]NEW BEST MODEL SAVED[/bold blink green]",
        border_style="green",
        expand=False
    )
    return panel

def print_final_summary(stats):
    table = Table(box=None)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")
    table.add_row("Final Train Loss", f"{stats.get('current_loss', 0):.4f}")
    table.add_row("Final Validation Loss", f"{stats.get('val_loss', 0):.4f}")
    table.add_row("Best Validation Loss", f"{stats.get('best_val_loss', 0):.4f}")
    table.add_row("Final Perplexity", f"{stats.get('perplexity', 0):.2f}")
    table.add_row("Total Epochs", str(stats.get('epoch', 0)))
    table.add_row("Total Tokens Processed", str(stats.get('total_tokens', 0)))
    table.add_row("Training Duration", stats.get('duration', '00:00:00'))
    table.add_row("Best Model Path", str(stats.get('best_model_path', 'None')))
    
    panel = Panel(
        Align.center(table),
        title="[bold magenta]INSTRUCTION TUNING COMPLETE[/bold magenta]",
        border_style="magenta",
        expand=False
    )
    return panel
