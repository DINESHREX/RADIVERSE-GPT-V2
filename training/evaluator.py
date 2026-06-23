import torch
import math
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent))
import config

class Evaluator:
    def __init__(self, dataloader):
        self.dataloader = dataloader
        self.device = config.DEVICE

    def evaluate(self, model, eval_iters=10):
        model.eval()
        losses = []
        
        with torch.no_grad():
            for _ in range(eval_iters):
                x, y = self.dataloader.get_batch()
                x, y = x.to(self.device), y.to(self.device)
                
                with torch.amp.autocast("cuda", enabled=(self.device.type == 'cuda')):
                    logits = model(x)
                    logits_flat = logits.reshape(-1, config.VOCAB_SIZE)
                    targets_flat = y.reshape(-1).long()
                    loss = torch.nn.functional.cross_entropy(logits_flat, targets_flat)
                    
                losses.append(loss.item())
                
        avg_loss = sum(losses) / len(losses)
        perplexity = math.exp(avg_loss) if avg_loss < 20 else float('inf')
        
        model.train()
        return avg_loss, perplexity
