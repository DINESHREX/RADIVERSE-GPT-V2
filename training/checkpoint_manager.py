import torch
import os
import glob
from pathlib import Path
from datetime import datetime

import sys
sys.path.append(str(Path(__file__).parent.parent))
import config

class CheckpointManager:
    def __init__(self):
        self.checkpoint_dir = config.CHECKPOINT_DIR
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
    def save_checkpoint(self, model, optimizer, scaler, step, train_loss, val_loss=None, **kwargs):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ckpt_step_{step}_{timestamp}.pt"
        filepath = os.path.join(self.checkpoint_dir, filename)
        
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'step': step,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'timestamp': timestamp
        }
        
        for k, v in kwargs.items():
            checkpoint[k] = v
            
        torch.save(checkpoint, filepath)
        
        # Cleanup old checkpoints
        checkpoints = glob.glob(os.path.join(self.checkpoint_dir, "ckpt_step_*.pt"))
        checkpoints.sort(key=os.path.getctime, reverse=True)
        for old_ckpt in checkpoints[3:]:
            try:
                os.remove(old_ckpt)
            except OSError:
                pass
                
        return filepath
        
    def load_checkpoint(self, filepath, model, optimizer=None, scaler=None):
        checkpoint = torch.load(filepath, map_location=config.DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
        if scaler is not None and 'scaler_state_dict' in checkpoint:
            try:
                scaler.load_state_dict(checkpoint['scaler_state_dict'])
            except RuntimeError:
                pass
            
        return checkpoint['step'], checkpoint['train_loss']
        
    def latest_checkpoint(self):
        checkpoints = glob.glob(os.path.join(self.checkpoint_dir, "*.pt"))
        if not checkpoints:
            return None
        return max(checkpoints, key=os.path.getctime)
