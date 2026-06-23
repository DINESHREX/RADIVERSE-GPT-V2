import time
import torch
import torch.nn as nn
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

import sys
sys.path.append(str(Path(__file__).parent.parent))
import config
from training.checkpoint_manager import CheckpointManager
from training.evaluator import Evaluator

class Trainer:
    def __init__(self, model, train_loader, val_loader=None):
        self.model = model.to(config.DEVICE)
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=config.LEARNING_RATE, 
            weight_decay=config.WEIGHT_DECAY
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=(config.DEVICE.type == 'cuda'))
        self.criterion = nn.CrossEntropyLoss()
        
        self.checkpoint_manager = CheckpointManager()
        self.evaluator = Evaluator(val_loader) if val_loader else None
        
        self.current_step = 0
        self.eval_interval = getattr(config, 'EVAL_INTERVAL', 1000)
        
        self.console = Console()
        self._display_initialization()

    def _display_initialization(self):
        total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        table = Table(show_header=False, box=None)
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")
        
        table.add_row("Model Parameters", f"{total_params:,}")
        table.add_row("Optimizer", "AdamW")
        table.add_row("Learning Rate", str(config.LEARNING_RATE))
        table.add_row("Weight Decay", str(config.WEIGHT_DECAY))
        table.add_row("Mixed Precision Status", "Enabled" if config.DEVICE.type == 'cuda' else "Disabled")
        table.add_row("Gradient Clipping Status", f"Enabled (max_norm={config.GRAD_CLIP})")

        panel = Panel(
            table,
            title="[bold blue]TRAINING PIPELINE INITIALIZED[/bold blue]",
            expand=False,
            border_style="blue"
        )
        self.console.print(panel)

    def train_step(self):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        
        accumulated_loss = 0.0
        total_tokens = 0
        
        t0 = time.time()
        
        for micro_step in range(config.GRADIENT_ACCUMULATION_STEPS):
            x, y = self.train_loader.get_batch()
            x, y = x.to(config.DEVICE, non_blocking=True), y.to(config.DEVICE, non_blocking=True)
            
            with torch.amp.autocast("cuda", enabled=(config.DEVICE.type == 'cuda')):
                logits = self.model(x)
                logits_flat = logits.reshape(-1, config.VOCAB_SIZE)
                targets_flat = y.reshape(-1).long()
                loss = self.criterion(logits_flat, targets_flat)
                loss = loss / config.GRADIENT_ACCUMULATION_STEPS
                
            self.scaler.scale(loss).backward()
            
            accumulated_loss += loss.item()
            total_tokens += x.numel()
            
        # NaN / Inf Protection Check before optimizer step
        if torch.isnan(torch.tensor(accumulated_loss)) or torch.isinf(torch.tensor(accumulated_loss)):
            raise ValueError(f"Loss is NaN or Inf: {accumulated_loss}")
            
        # Gradient Clipping
        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=config.GRAD_CLIP)
        
        # Optimizer Step & Scaler Update
        self.scaler.step(self.optimizer)
        self.scaler.update()
        
        self.current_step += 1
        
        t1 = time.time()
        dt = t1 - t0
        tokens_per_sec = total_tokens / dt
        
        gpu_mem = torch.cuda.memory_allocated() / (1024**2) if config.DEVICE.type == 'cuda' else 0
        
        return {
            'step': self.current_step,
            'loss': accumulated_loss,
            'lr': config.LEARNING_RATE,
            'grad_norm': grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm,
            'tokens_per_sec': tokens_per_sec,
            'gpu_mem': gpu_mem
        }

    def display_step_dashboard(self, stats):
        table = Table(show_header=True, header_style="bold magenta", box=None)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", justify="right")
        
        table.add_row("Step", str(stats['step']))
        table.add_row("Current Epoch Estimate", f"{(stats['step'] * config.BATCH_SIZE * config.BLOCK_SIZE) / 557044531:.4f}")
        table.add_row("Total Tokens Processed", f"{stats['step'] * config.BATCH_SIZE * config.BLOCK_SIZE:,}")
        table.add_row("Loss", f"{stats['loss']:.4f}")
        table.add_row("Running Average Loss", f"{stats['loss']:.4f}")  # Simplified for test scope
        table.add_row("Learning Rate", f"{stats['lr']:.2e}")
        table.add_row("Gradient Norm", f"{stats['grad_norm']:.4f}")
        table.add_row("Tokens Per Second", f"{stats['tokens_per_sec']:,.0f}")
        table.add_row("GPU Usage", f"{stats['gpu_mem']:.2f} MB")

        panel = Panel(
            table,
            title="[bold yellow]TRAIN STEP DASHBOARD[/bold yellow]",
            expand=False,
            border_style="yellow"
        )
        self.console.print(panel)
