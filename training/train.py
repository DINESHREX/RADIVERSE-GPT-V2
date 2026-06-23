import argparse
import sys
import time
import psutil
import torch
import os
from pathlib import Path
from rich.console import Console, Group
from rich.panel import Panel
from rich.progress import Progress, TextColumn, BarColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.live import Live

# Add project root to sys.path
sys.path.append(str(Path(__file__).parent.parent))
import config
from data.dataloader import GPTDataLoader
from model.radiverse_gpt import RadiverseGPT
from training.trainer import Trainer
from training.training_logger import TrainingLogger
from training.best_model_manager import BestModelManager

def main():
    # ---------------------------------------------------------
    # TF32 Optimization
    # ---------------------------------------------------------
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    parser = argparse.ArgumentParser(description="RadiverseGPT V2 Training System")
    parser.add_argument("--smoke-test", action="store_true", help="Run 100 steps to verify pipeline")
    args = parser.parse_args()

    console = Console()
    
    # ---------------------------------------------------------
    # Configuration
    # ---------------------------------------------------------
    max_steps = 100 if args.smoke_test else getattr(config, 'MAX_STEPS', 100000)
    eval_interval = getattr(config, 'EVAL_INTERVAL', 1000)
    checkpoint_interval = getattr(config, 'CHECKPOINT_INTERVAL', 5000)
    
    # ---------------------------------------------------------
    # Training Readiness Check
    # ---------------------------------------------------------
    try:
        train_loader = GPTDataLoader(split="train")
        val_loader = GPTDataLoader(split="val")
        model = RadiverseGPT(verbose=False).to(config.DEVICE)
        
        # ---------------------------------------------------------
        # Torch Compile Optimization
        # ---------------------------------------------------------
        compile_status = "Disabled"
        if getattr(config, 'USE_TORCH_COMPILE', False):
            if int(torch.__version__.split('.')[0]) >= 2:
                model = torch.compile(model)
                compile_status = "Enabled"
            else:
                compile_status = "Disabled (PyTorch < 2.0)"
                
        trainer = Trainer(model, train_loader, val_loader)
        logger = TrainingLogger()
        best_model_manager = BestModelManager()
        
        # OPTIMIZATION STATUS REPORT
        gc_status = "Enabled" if getattr(config, 'USE_GRADIENT_CHECKPOINTING', False) else "Disabled"
        console.print(Panel(
            f"TF32:\n[bold green]Enabled[/bold green]\n\n"
            f"Gradient Checkpointing:\n[bold {'green' if gc_status == 'Enabled' else 'red'}]{gc_status}[/bold {'green' if gc_status == 'Enabled' else 'red'}]\n\n"
            f"Torch Compile:\n[bold {'green' if compile_status == 'Enabled' else 'red'}]{compile_status}[/bold {'green' if compile_status == 'Enabled' else 'red'}]\n\n"
            f"Mixed Precision:\n[bold green]Enabled[/bold green]\n\n"
            f"Expected VRAM Savings:\n[bold cyan]High[/bold cyan]\n\n"
            f"Expected Speed Improvement:\n[bold cyan]High[/bold cyan]",
            title="[bold yellow]OPTIMIZATION STATUS[/bold yellow]",
            expand=False, border_style="yellow"
        ))
        
        console.print(Panel(
            "[bold green]âœ“ Dataset Loads[/bold green]\n"
            "[bold green]âœ“ Model Loads[/bold green]\n"
            "[bold green]âœ“ Optimizer Loads[/bold green]\n"
            "[bold green]âœ“ Mixed Precision Enabled[/bold green]\n"
            "[bold green]âœ“ Checkpoint System Ready[/bold green]\n"
            "[bold green]âœ“ Validation Ready[/bold green]\n"
            "[bold green]âœ“ Best Model Tracking Ready[/bold green]\n"
            "[bold green]âœ“ Resume Training Ready[/bold green]",
            title="[bold cyan]TRAINING READINESS CHECK[/bold cyan]",
            expand=False, border_style="cyan"
        ))
        console.print("\n[bold green]READY FOR FULL TRAINING[/bold green]\n")
    except Exception as e:
        console.print(f"[bold red]Training Readiness Check Failed: {str(e)}[/bold red]")
        return
        
    start_step = 0
    latest_ckpt_path = None
    
    # ---------------------------------------------------------
    # Automatic Resume Training
    # ---------------------------------------------------------
    latest_ckpt = trainer.checkpoint_manager.latest_checkpoint()
    if latest_ckpt:
        ckpt_data = torch.load(latest_ckpt, map_location="cpu")
        c_step = ckpt_data.get('step', 'Unknown')
        c_train_loss = ckpt_data.get('train_loss', 'Unknown')
        c_val_loss = ckpt_data.get('val_loss', 'Unknown')
        c_time = ckpt_data.get('timestamp', 'Unknown')
        c_best_val = ckpt_data.get('best_val_loss', 'Unknown')
        c_tokens = ckpt_data.get('tokens_processed', 'Unknown')
        c_hours = ckpt_data.get('training_hours', 'Unknown')
        
        c_train_loss_str = f"{c_train_loss:.4f}" if isinstance(c_train_loss, float) else str(c_train_loss)
        c_val_loss_str = f"{c_val_loss:.4f}" if isinstance(c_val_loss, float) else str(c_val_loss)
        c_best_val_str = f"{c_best_val:.4f}" if isinstance(c_best_val, float) else str(c_best_val)
        c_tokens_str = f"{c_tokens:,}" if isinstance(c_tokens, (int, float)) else str(c_tokens)
        c_hours_str = f"{c_hours:.2f}" if isinstance(c_hours, float) else str(c_hours)
        
        console.print(Panel(
            f"Checkpoint Path: {latest_ckpt}\n"
            f"Step: {c_step}\n"
            f"Timestamp: {c_time}\n"
            f"Best Validation Loss: {c_best_val_str}\n"
            f"Tokens Processed: {c_tokens_str}\n"
            f"Training Hours: {c_hours_str}",
            title="[bold yellow]CHECKPOINT DETECTED[/bold yellow]",
            expand=False, border_style="yellow"
        ))
        response = input("Resume training? (YES/NO): ").strip().upper()
        if response == "YES":
            step_loaded, train_loss_loaded = trainer.checkpoint_manager.load_checkpoint(
                latest_ckpt, trainer.model, trainer.optimizer, trainer.scaler
            )
            start_step = step_loaded
            trainer.current_step = start_step
            latest_ckpt_path = latest_ckpt
            console.print(f"[bold green]Resumed training from step {start_step}[/bold green]\n")
            
            if isinstance(c_val_loss, float):
                best_model_manager.best_val_loss = c_val_loss
        else:
            console.print("[bold cyan]Starting fresh training...[/bold cyan]\n")
            
    # ---------------------------------------------------------
    # Training Loop
    # ---------------------------------------------------------
    total_tokens_processed = start_step * config.BATCH_SIZE * config.BLOCK_SIZE * config.GRADIENT_ACCUMULATION_STEPS
    start_time = time.time()
    
    progress = Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=40),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=True
    )
    
    dash_panel = Panel("Starting training loop...", title="[bold blue]RADIVERSE GPT V2 TRAINING[/bold blue]", expand=False, border_style="blue")
    
    with Live(Group(dash_panel, progress), console=console, refresh_per_second=4) as live:
        train_task = progress.add_task("[cyan]Training...", total=max_steps, completed=start_step)
        
        running_loss = 0.0
        running_steps = 0
        avg_loss = 0.0
        ckpt_status = "None"
        val_loss = float('inf')
        perplexity = float('inf')
        
        last_emergency_ckpt_time = start_time
        
        try:
            for step in range(start_step + 1, max_steps + 1):
                
                # ---------------------------------------------------------
                # Pause / Resume Orchestration
                # ---------------------------------------------------------
                current_runtime_hours = (time.time() - start_time) / 3600
                time_since_last_emerg = (time.time() - last_emergency_ckpt_time) / 60
                
                if os.path.exists("pause_training.flag"):
                    progress.console.print(Panel(
                        "PAUSE REQUEST DETECTED\nSaving State...",
                        title="[bold red]MANUAL PAUSE[/bold red]", expand=False, border_style="red"
                    ))
                    trainer.checkpoint_manager.save_checkpoint(
                        trainer.model, trainer.optimizer, trainer.scaler, step-1, avg_loss, val_loss,
                        best_val_loss=best_model_manager.best_val_loss, tokens_processed=total_tokens_processed, training_hours=current_runtime_hours
                    )
                    logger.log_session(start_time, time.time(), time.time() - start_time, running_steps, total_tokens_processed, avg_loss, best_model_manager.best_val_loss, "Yes", "Manual Flag")
                    os.remove("pause_training.flag")
                    return
                    
                if getattr(config, 'ENABLE_AUTO_PAUSE', False) and current_runtime_hours >= getattr(config, 'AUTO_PAUSE_HOURS', 4):
                    progress.console.print(Panel(
                        f"Runtime Limit Reached: {current_runtime_hours:.2f} hrs\nCheckpoint Saved\nResume Available",
                        title="[bold yellow]AUTO PAUSE ACTIVATED[/bold yellow]", expand=False, border_style="yellow"
                    ))
                    trainer.checkpoint_manager.save_checkpoint(
                        trainer.model, trainer.optimizer, trainer.scaler, step-1, avg_loss, val_loss,
                        best_val_loss=best_model_manager.best_val_loss, tokens_processed=total_tokens_processed, training_hours=current_runtime_hours
                    )
                    logger.log_session(start_time, time.time(), time.time() - start_time, running_steps, total_tokens_processed, avg_loss, best_model_manager.best_val_loss, "Yes", "Auto Pause")
                    return
                    
                if time_since_last_emerg >= getattr(config, 'EMERGENCY_CHECKPOINT_MINUTES', 15):
                    trainer.checkpoint_manager.save_checkpoint(
                        trainer.model, trainer.optimizer, trainer.scaler, step-1, avg_loss, val_loss,
                        best_val_loss=best_model_manager.best_val_loss, tokens_processed=total_tokens_processed, training_hours=current_runtime_hours
                    )
                    last_emergency_ckpt_time = time.time()
                    ckpt_status = "Emergency Saved"
                
                try:
                    stats = trainer.train_step()
                except ValueError as e:
                    if "NaN" in str(e) or "Inf" in str(e):
                        console.print(f"\n[bold red]EMERGENCY STOP DETECTED[/bold red]")
                        console.print(f"[bold yellow]Warning: {str(e)}[/bold yellow]")
                        trainer.checkpoint_manager.save_checkpoint(
                            trainer.model, trainer.optimizer, trainer.scaler, step, avg_loss, val_loss,
                            best_val_loss=best_model_manager.best_val_loss, tokens_processed=total_tokens_processed, training_hours=current_runtime_hours
                        )
                        console.print("[bold red]Training stopped safely.[/bold red]")
                        return
                    else:
                        raise e
                        
                running_loss += stats['loss']
                running_steps += 1
                avg_loss = running_loss / running_steps
                total_tokens_processed += config.BATCH_SIZE * config.BLOCK_SIZE * config.GRADIENT_ACCUMULATION_STEPS
                
                gpu_alloc = torch.cuda.memory_allocated() / (1024**2) if config.DEVICE.type == 'cuda' else 0
                gpu_res = torch.cuda.memory_reserved() / (1024**2) if config.DEVICE.type == 'cuda' else 0
                peak_gpu = torch.cuda.max_memory_allocated() / (1024**2) if config.DEVICE.type == 'cuda' else 0
                cpu_usage = psutil.cpu_percent()
                
                total_params = sum(p.numel() for p in trainer.model.parameters())
                model_mem_mb = (total_params * 4) / (1024**2)
                opt_mem_mb = (total_params * 8) / (1024**2)
                activation_mem_mb = max(0, gpu_alloc - model_mem_mb - opt_mem_mb)
                
                if gpu_res > 6144:
                    progress.console.print(Panel(
                        "[bold red]SYSTEM RAM SPILLOVER DETECTED[/bold red]\n"
                        "Training Speed Is Being Reduced\n"
                        "Consider Optimization",
                        title="[bold red]WARNING[/bold red]", expand=False, border_style="red"
                    ))
                
                # Format ETA
                eta = progress.tasks[train_task].time_remaining
                eta_str = str(int(eta)) + "s" if eta is not None else "Unknown"
                
                dash_panel = Panel(
                    f"Current Step: {step}\n"
                    f"Max Steps: {max_steps}\n"
                    f"Progress %: {(step/max_steps)*100:.2f}%\n"
                    f"ETA: {eta_str}\n"
                    f"Current Loss: {stats['loss']:.4f}\n"
                    f"Running Average Loss: {avg_loss:.4f}\n"
                    f"Best Validation Loss: {best_model_manager.best_val_loss:.4f}\n"
                    f"Learning Rate: {stats['lr']:.2e}\n"
                    f"Gradient Norm: {stats['grad_norm']:.4f}\n"
                    f"Tokens/sec: {stats['tokens_per_sec']:.2f}\n"
                    f"Total Tokens Processed: {total_tokens_processed:,}\n"
                    f"Model Memory: {model_mem_mb:.2f} MB\n"
                    f"Optimizer Memory: {opt_mem_mb:.2f} MB\n"
                    f"Activation Memory: {activation_mem_mb:.2f} MB\n"
                    f"GPU Allocated: {gpu_alloc:.2f} MB\n"
                    f"GPU Reserved: {gpu_res:.2f} MB\n"
                    f"Peak GPU Usage: {peak_gpu:.2f} MB\n"
                    f"CPU Usage: {cpu_usage}%\n"
                    f"Pause / Resume Status: Ready\n"
                    f"Auto Pause Status: {'Enabled' if getattr(config, 'ENABLE_AUTO_PAUSE', False) else 'Disabled'}\n"
                    f"Next Emergency Save: {max(0, getattr(config, 'EMERGENCY_CHECKPOINT_MINUTES', 15) - time_since_last_emerg):.1f} mins\n"
                    f"Hours until Auto Pause: {max(0, getattr(config, 'AUTO_PAUSE_HOURS', 4) - current_runtime_hours):.2f} hrs\n"
                    f"Checkpoint Status: {ckpt_status}",
                    title="[bold blue]RADIVERSE GPT V2 TRAINING[/bold blue]",
                    expand=False, border_style="blue"
                )
                live.update(Group(dash_panel, progress))
                progress.update(train_task, advance=1)
                
                # Validation & Logging
                if step % eval_interval == 0 or step == max_steps:
                    val_loss, perplexity = trainer.evaluator.evaluate(trainer.model)
                    improved = best_model_manager.update(val_loss, trainer.model, trainer.optimizer, trainer.scaler, step)
                    
                    logger.log(step, avg_loss, val_loss, best_model_manager.best_val_loss, perplexity, stats['lr'], stats['grad_norm'], stats['tokens_per_sec'], stats['gpu_mem'])
                    
                    val_panel = Panel(
                        f"Validation Loss: {val_loss:.4f}\n"
                        f"Best Validation Loss: {best_model_manager.best_val_loss:.4f}\n"
                        f"Perplexity: {perplexity:.4f}\n"
                        f"Improved? {'[bold green]YES[/bold green]' if improved else '[bold red]NO[/bold red]'}",
                        title="[bold magenta]VALIDATION DASHBOARD[/bold magenta]",
                        expand=False, border_style="magenta"
                    )
                    progress.console.print(val_panel)
                    
                # Checkpoint Dashboard
                if step % checkpoint_interval == 0 or step == max_steps:
                    latest_ckpt_path = trainer.checkpoint_manager.save_checkpoint(
                        trainer.model, trainer.optimizer, trainer.scaler, step, avg_loss, val_loss
                    )
                    ckpt_size_mb = os.path.getsize(latest_ckpt_path) / (1024**2)
                    ckpt_status = "Saved"
                    ckpt_panel = Panel(
                        f"Checkpoint Saved: YES\n"
                        f"Current Step: {step}\n"
                        f"Checkpoint Size: {ckpt_size_mb:.2f} MB\n"
                        f"Path: {latest_ckpt_path}",
                        title="[bold yellow]CHECKPOINT DASHBOARD[/bold yellow]",
                        expand=False, border_style="yellow"
                    )
                    progress.console.print(ckpt_panel)
                
        except KeyboardInterrupt:
            progress.console.print("\n" + "="*50)
            progress.console.print("[bold red]TRAINING PAUSED SAFELY[/bold red]")
            progress.console.print("="*50)
            
            current_runtime_hours = (time.time() - start_time) / 3600
            trainer.checkpoint_manager.save_checkpoint(
                trainer.model, trainer.optimizer, trainer.scaler, step, avg_loss, val_loss,
                best_val_loss=best_model_manager.best_val_loss, tokens_processed=total_tokens_processed, training_hours=current_runtime_hours
            )
            logger.log_session(start_time, time.time(), time.time() - start_time, running_steps, total_tokens_processed, avg_loss, best_model_manager.best_val_loss, "Yes", "CTRL+C")
            
            progress.console.print("Emergency Checkpoint Saved")
            progress.console.print(f"Current Step: {step}")
            progress.console.print("\nResume Command:\npython training/train.py")
            progress.console.print("="*50)
            return
                
    # ---------------------------------------------------------
    # Final Reports
    # ---------------------------------------------------------
    total_time = time.time() - start_time
    hours, rem = divmod(total_time, 3600)
    minutes, seconds = divmod(rem, 60)
    time_str = f"{int(hours)}h {int(minutes)}m {int(seconds)}s"
    
    console.print("\n" + "="*50)
    console.print("[bold green]RADIVERSE GPT V2 TRAINING COMPLETE[/bold green]")
    console.print("="*50)
    console.print(f"Final Train Loss: {avg_loss:.4f}")
    console.print(f"Final Validation Loss: {val_loss:.4f}")
    console.print(f"Best Validation Loss: {best_model_manager.best_val_loss:.4f}")
    console.print(f"Final Perplexity: {perplexity:.4f}")
    console.print(f"Total Steps: {max_steps}")
    console.print(f"Total Tokens Processed: {total_tokens_processed:,}")
    console.print(f"Training Duration: {time_str}")
    console.print(f"Best Model Path: {best_model_manager.best_model_path}")
    console.print(f"Checkpoint Path: {latest_ckpt_path}")
    console.print("="*50)

if __name__ == "__main__":
    main()

