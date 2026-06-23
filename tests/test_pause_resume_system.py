import sys
import os
import torch
import time
from pathlib import Path
from rich.console import Console

sys.path.append(str(Path(__file__).parent.parent))
import config
from data.dataloader import GPTDataLoader
from model.radiverse_gpt import RadiverseGPT
from training.trainer import Trainer

def test_pause_resume_system():
    console = Console()
    console.print("[bold cyan]Starting Pause / Resume System Test...[/bold cyan]")
    
    # Setup minimal environment
    config.MAX_STEPS = 10
    config.BATCH_SIZE = 1
    config.BLOCK_SIZE = 64
    config.CHECKPOINT_DIR = Path("tests/test_checkpoints")
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    
    train_loader = GPTDataLoader(split="train")
    model = RadiverseGPT(verbose=False).to(config.DEVICE)
    trainer = Trainer(model, train_loader, None)
    trainer.checkpoint_manager.checkpoint_dir = config.CHECKPOINT_DIR
    
    # 1. Test Checkpoint Dictionary Schema with Kwargs
    console.print("[bold yellow]Testing Checkpoint Kwargs...[/bold yellow]")
    ckpt_path = trainer.checkpoint_manager.save_checkpoint(
        trainer.model, trainer.optimizer, trainer.scaler, 5, 4.2, 
        best_val_loss=3.5, tokens_processed=5000, training_hours=1.5
    )
    
    ckpt_data = torch.load(ckpt_path, map_location="cpu")
    assert ckpt_data['best_val_loss'] == 3.5
    assert ckpt_data['tokens_processed'] == 5000
    assert ckpt_data['training_hours'] == 1.5
    console.print("[bold green]✓ Checkpoint Dictionary Updated Correctly[/bold green]")
    
    # 2. Test Backward Compatibility (Old Checkpoint format)
    console.print("[bold yellow]Testing Backward Compatibility...[/bold yellow]")
    old_ckpt_path = config.CHECKPOINT_DIR / "old_ckpt.pt"
    old_checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': trainer.optimizer.state_dict(),
        'scaler_state_dict': trainer.scaler.state_dict(),
        'step': 100,
        'train_loss': 5.0,
        'val_loss': 4.5
    }
    torch.save(old_checkpoint, old_ckpt_path)
    
    loaded_step, train_loss = trainer.checkpoint_manager.load_checkpoint(
        old_ckpt_path, trainer.model, trainer.optimizer, trainer.scaler
    )
    assert loaded_step == 100
    console.print("[bold green]✓ Backward Compatibility Verified[/bold green]")
    
    # 3. Clean up
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    if os.path.exists(old_ckpt_path):
        os.remove(old_ckpt_path)
    
    console.print("\n[bold green]ALL PAUSE / RESUME TESTS PASSED[/bold green]")
    console.print("[bold magenta]PAUSE / RESUME SYSTEM READY[/bold magenta]")

if __name__ == "__main__":
    test_pause_resume_system()
