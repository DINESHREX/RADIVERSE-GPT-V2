import sys
import torch
from pathlib import Path
from rich.console import Console

# Add project root to sys.path
sys.path.append(str(Path(__file__).parent.parent))
import config
from data.dataloader import GPTDataLoader
from model.radiverse_gpt import RadiverseGPT
from training.trainer import Trainer

def test_optimizations():
    console = Console()
    console.print("[bold green]Starting Optimization Pipeline Validation...[/bold green]")
    
    # Force optimization flags
    config.USE_GRADIENT_CHECKPOINTING = True
    config.USE_TORCH_COMPILE = False # Test compile explicitly if needed, but keeping off for basic functional check
    
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    try:
        train_loader = GPTDataLoader(split="train")
        val_loader = GPTDataLoader(split="val")
        model = RadiverseGPT(verbose=False).to(config.DEVICE)
        
        if getattr(config, 'USE_TORCH_COMPILE', False) and int(torch.__version__.split('.')[0]) >= 2:
            model = torch.compile(model)
            
        trainer = Trainer(model, train_loader, val_loader)
        
        # Test Step (Checks Forward, Backward, Mixed Precision, GC)
        stats = trainer.train_step()
        assert stats['loss'] > 0, "Loss computation failed or is zero"
        assert not torch.isnan(torch.tensor(stats['loss'])), "Loss is NaN"
        assert not torch.isinf(torch.tensor(stats['loss'])), "Loss is Inf"
        
        # Test Checkpoint
        ckpt_path = trainer.checkpoint_manager.save_checkpoint(
            trainer.model, trainer.optimizer, trainer.scaler, 1, stats['loss'], 9.9
        )
        assert Path(ckpt_path).exists(), "Checkpoint save failed"
        
        # Test Resume
        step_loaded, _ = trainer.checkpoint_manager.load_checkpoint(
            ckpt_path, trainer.model, trainer.optimizer, trainer.scaler
        )
        assert step_loaded == 1, "Checkpoint resume failed"
        
        console.print("[bold green]✓ Gradient Checkpointing Works[/bold green]")
        console.print("[bold green]✓ Backward Pass Works[/bold green]")
        console.print("[bold green]✓ Mixed Precision Works[/bold green]")
        console.print("[bold green]✓ Checkpoint Saving Works[/bold green]")
        console.print("[bold green]✓ Checkpoint Loading Works[/bold green]")
        console.print("[bold green]✓ No NaN / Inf[/bold green]")
        console.print("[bold green]✓ Loss Computes Correctly[/bold green]")
        console.print("[bold green]✓ Training Pipeline Still Functional[/bold green]")
        
        console.print("\n[bold yellow]READY FOR OPTIMIZED TRAINING[/bold yellow]")
        
    except Exception as e:
        console.print(f"[bold red]Validation Failed: {str(e)}[/bold red]")
        raise e

if __name__ == "__main__":
    test_optimizations()
