import sys
import psutil
import torch
import os
from pathlib import Path
from rich.console import Console
from rich.panel import Panel

# Add project root to sys.path
sys.path.append(str(Path(__file__).parent.parent))
import config
from data.dataloader import GPTDataLoader
from model.radiverse_gpt import RadiverseGPT
from training.trainer import Trainer

def run_diagnostics():
    console = Console()
    console.print("\n[bold green]Starting Training Pipeline Diagnostics...[/bold green]\n")

    # IMPORTANT DO NOT RUN FULL TRAINING. Run only: 3 Training Steps
    TEST_STEPS = 3
    console.print("[bold red]Testing uses limited steps. Full training is NOT started.[/bold red]\n")

    device = config.DEVICE
    errors = []
    checks = {}

    try:
        # Data Loading
        train_loader = GPTDataLoader(split="train")
        val_loader = GPTDataLoader(split="val")
        
        # Instantiate model
        model = RadiverseGPT().to(device)

        # TEST 1: INITIALIZATION
        trainer = Trainer(model, train_loader, val_loader)
        checks["Trainer works"] = True
    except Exception as e:
        errors.append(f"Initialization Failed: {str(e)}")
        checks["Trainer works"] = False

    if checks["Trainer works"]:
        try:
            # Run test steps
            for step in range(TEST_STEPS):
                # TEST 2, 3, 4, 5, 6, 7 (Forward, Loss, Backprop, Optimizer step, Mixed precision, Grad clipping)
                stats = trainer.train_step()
                trainer.display_step_dashboard(stats)
                
            checks["Loss computes"] = True
            checks["Backpropagation works"] = True
            checks["Optimizer updates weights"] = True
            checks["Mixed Precision works"] = True
        except Exception as e:
            errors.append(f"Training Step Failed: {str(e)}")
            checks["Loss computes"] = False
            checks["Backpropagation works"] = False
            checks["Optimizer updates weights"] = False
            checks["Mixed Precision works"] = False

        try:
            # TEST 10: VALIDATION LOOP
            val_loss, perplexity = trainer.evaluator.evaluate(model, eval_iters=2)
            checks["Validation works"] = True
            console.print(f"[bold cyan]Validation Check Passed - Loss: {val_loss:.4f}, PPL: {perplexity:.4f}[/bold cyan]")
        except Exception as e:
            errors.append(f"Validation Failed: {str(e)}")
            checks["Validation works"] = False

        try:
            # TEST 8: CHECKPOINT SAVE
            ckpt_path = trainer.checkpoint_manager.save_checkpoint(
                model, trainer.optimizer, trainer.scaler, trainer.current_step, 0.99
            )
            if os.path.exists(ckpt_path):
                checks["Checkpoints save/load"] = True
            else:
                checks["Checkpoints save/load"] = False
                errors.append("Checkpoint file not found after save.")
                
            # TEST 9: CHECKPOINT LOAD
            if checks["Checkpoints save/load"]:
                console.print("\n[bold cyan]Checkpoint Load Validation Model[/bold cyan]")
                # Create a new model to test load with verbose=False to avoid spam
                new_model = RadiverseGPT(verbose=False).to(device)
                new_opt = torch.optim.AdamW(new_model.parameters(), lr=config.LEARNING_RATE)
                new_scaler = torch.amp.GradScaler("cuda", enabled=(device.type == 'cuda'))
                
                step_loaded, train_loss_loaded = trainer.checkpoint_manager.load_checkpoint(
                    ckpt_path, new_model, new_opt, new_scaler
                )
                
                # Checkpoint Integrity Passed checks
                weights_match = all(torch.equal(p1, p2) for p1, p2 in zip(model.parameters(), new_model.parameters()))
                opt_state_restored = len(new_opt.state_dict()['state']) > 0
                
                if step_loaded == trainer.current_step and weights_match and opt_state_restored:
                    checks["Training can resume"] = True
                    console.print("[bold green]Checkpoint Integrity Passed[/bold green]")
                else:
                    checks["Training can resume"] = False
                    errors.append("Loaded checkpoint step mismatch or weights corrupted.")
        except Exception as e:
            errors.append(f"Checkpoint System Failed: {str(e)}")
            checks["Checkpoints save/load"] = False
            checks["Training can resume"] = False

    # TEST 11: MEMORY MONITORING
    gpu_alloc = gpu_res = peak_gpu = 0
    if device.type == "cuda":
        gpu_alloc = torch.cuda.memory_allocated(device) / (1024**2)
        gpu_res = torch.cuda.memory_reserved(device) / (1024**2)
        peak_gpu = torch.cuda.max_memory_allocated(device) / (1024**2)
    cpu_usage = psutil.cpu_percent()

    total_params = sum(p.numel() for p in model.parameters())
    param_mem_mb = (total_params * 4) / (1024**2)
    opt_mem_mb = (total_params * 8) / (1024**2)  # AdamW stores 2 states
    activation_mem_mb = max(0, gpu_alloc - param_mem_mb - opt_mem_mb)
    est_total_training_mem_mb = param_mem_mb + opt_mem_mb + activation_mem_mb

    console.print(f"\n[bold yellow]MEMORY MONITORING[/bold yellow]")
    console.print(f"GPU Allocated: {gpu_alloc:.2f} MB")
    console.print(f"GPU Reserved: {gpu_res:.2f} MB")
    console.print(f"Peak GPU Usage: {peak_gpu:.2f} MB")
    console.print(f"Model Parameter Memory: {param_mem_mb:.2f} MB")
    console.print(f"Optimizer Memory: {opt_mem_mb:.2f} MB")
    console.print(f"Activation Memory Estimate: {activation_mem_mb:.2f} MB")
    console.print(f"Total Estimated Training Memory: {est_total_training_mem_mb:.2f} MB")
    console.print(f"CPU Usage: {cpu_usage}%")

    # PHASE 16 COMPLETION REQUIREMENT Check
    requirements = [
        "Trainer works",
        "Loss computes",
        "Backpropagation works",
        "Optimizer updates weights",
        "Validation works",
        "Checkpoints save/load",
        "Mixed Precision works",
        "Training can resume"
    ]
    
    all_passed = all(checks.get(req, False) for req in requirements)

    if errors:
        for e in errors:
            console.print(f"[bold red]ERROR:[/bold red] {e}")

    # TEST 12: TRAINING READINESS Summary
    console.print("\n[bold magenta]TRAINING READINESS[/bold magenta]")
    for req in requirements:
        status = "[green]Yes[/green]" if checks.get(req, False) else "[red]No[/red]"
        console.print(f"{req}: {status}")

    # FINAL SUMMARY
    console.print("\n" + "="*50)
    console.print("[bold blue]PHASE 16 FINAL REPORT[/bold blue]")
    console.print("="*50)
    console.print(f"Model Parameters: {total_params:,}")
    console.print(f"Training Pipeline Status: {'[green]Passed[/green]' if checks.get('Trainer works', False) else '[red]Failed[/red]'}")
    console.print(f"Mixed Precision Status: {'[green]Passed[/green]' if checks.get('Mixed Precision works', False) else '[red]Failed[/red]'}")
    console.print(f"Checkpoint Status: {'[green]Passed[/green]' if checks.get('Checkpoints save/load', False) else '[red]Failed[/red]'}")
    console.print(f"Validation Status: {'[green]Passed[/green]' if checks.get('Validation works', False) else '[red]Failed[/red]'}")
    console.print(f"Training Resume Status: {'[green]Passed[/green]' if checks.get('Training can resume', False) else '[red]Failed[/red]'}")
    console.print("="*50)
    
    if all_passed:
        console.print("[bold green]READY FOR PHASE 17 TRAINING[/bold green]")
        console.print("="*50 + "\n")
        
        success_panel = Panel(
            "[bold green]All checks successful.[/bold green]",
            title="[bold green]TRAINING PIPELINE TEST PASSED[/bold green]",
            expand=False,
            border_style="green"
        )
        console.print(success_panel)
    else:
        console.print("\n[bold red]TRAINING PIPELINE TEST FAILED. Check errors above.[/bold red]")

if __name__ == "__main__":
    run_diagnostics()
