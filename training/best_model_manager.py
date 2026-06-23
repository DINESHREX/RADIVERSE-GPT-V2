import torch
import os
from pathlib import Path
from rich.console import Console
from rich.panel import Panel

import sys
sys.path.append(str(Path(__file__).parent.parent))
import config

class BestModelManager:
    def __init__(self):
        self.best_val_loss = float('inf')
        self.checkpoint_dir = config.CHECKPOINT_DIR
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.best_model_path = os.path.join(self.checkpoint_dir, "best_model.pt")
        self.console = Console()

    def update(self, val_loss, model, optimizer, scaler, step):
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            
            checkpoint = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'step': step,
                'val_loss': val_loss
            }
            torch.save(checkpoint, self.best_model_path)
            
            self.console.print(Panel(
                f"[bold green]NEW BEST MODEL SAVED[/bold green]\nValidation Loss improved to: {val_loss:.4f}",
                border_style="green",
                expand=False
            ))
            return True
        return False
