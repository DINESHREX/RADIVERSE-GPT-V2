import csv
import os
from pathlib import Path
from datetime import datetime

class TrainingLogger:
    def __init__(self, log_dir="logs", filename="training_log.csv"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.filepath = self.log_dir / filename
        
        if not self.filepath.exists():
            with open(self.filepath, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "step", "train_loss", "val_loss", "best_val_loss", "perplexity", 
                    "learning_rate", "grad_norm", "tokens_per_second", 
                    "gpu_memory_mb", "timestamp"
                ])

    def log(self, step, train_loss, val_loss, best_val_loss, perplexity, lr, grad_norm, tokens_per_sec, gpu_mem):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.filepath, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                step, 
                f"{train_loss:.4f}", 
                f"{val_loss:.4f}", 
                f"{best_val_loss:.4f}",
                f"{perplexity:.4f}", 
                f"{lr:.2e}", 
                f"{grad_norm:.4f}", 
                f"{tokens_per_sec:.2f}", 
                f"{gpu_mem:.2f}", 
                timestamp
            ])

    def log_session(self, start_time, end_time, duration, steps_completed, tokens_processed, avg_loss, best_val_loss, checkpoint_saved, pause_reason):
        session_file = self.log_dir / "training_sessions.csv"
        file_exists = session_file.exists()
        
        with open(session_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "session_start", "session_end", "duration_seconds", "steps_completed",
                    "tokens_processed", "avg_loss", "best_val_loss", "checkpoint_saved", "pause_reason"
                ])
            writer.writerow([
                start_time, end_time, f"{duration:.2f}", steps_completed,
                tokens_processed, f"{avg_loss:.4f}", f"{best_val_loss:.4f}", 
                checkpoint_saved, pause_reason
            ])
