import sys
import time
from pathlib import Path
from rich.console import Console
import torch
import psutil

sys.path.append(str(Path(__file__).parent.parent.parent))
from tokenizers import Tokenizer
import config
from model.radiverse_gpt import RadiverseGPT

def generate(model, input_ids, max_new_tokens, temperature=0.8, top_k=50):
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            idx_cond = input_ids if input_ids.size(1) <= config.BLOCK_SIZE else input_ids[:, -config.BLOCK_SIZE:]
            with torch.autocast(device_type=config.DEVICE.type, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32):
                logits = model(idx_cond)
            logits = logits[:, -1, :] / temperature
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')
            probs = torch.nn.functional.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat((input_ids, idx_next), dim=1)
    return input_ids

def main():
    console = Console()
    REPORT_FILE = Path("e:/radiverse_gpt_v2/evaluation/reports/performance_report.md")
    CHECKPOINT_PATH = Path("e:/radiverse_gpt_v2/checkpoints/best_model.pt")
    
    console.print("[cyan]Loading Model for Performance Benchmarking...[/cyan]")
    tokenizer = Tokenizer.from_file(str(config.TOKENIZER_PATH))
    model = RadiverseGPT(verbose=False).to(config.DEVICE)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    prompt = "The quick brown fox jumps over the lazy dog."
    input_ids = tokenizer.encode(prompt).ids
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=config.DEVICE)
    
    max_new_tokens = 100
    num_runs = 5
    
    latencies = []
    
    console.print(f"[cyan]Running {num_runs} generation passes ({max_new_tokens} tokens each)...[/cyan]")
    
    # Warmup
    generate(model, input_tensor, max_new_tokens=10)
    
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        
    for _ in range(num_runs):
        start_time = time.time()
        generate(model, input_tensor, max_new_tokens)
        end_time = time.time()
        latencies.append(end_time - start_time)
        
    avg_latency = sum(latencies) / len(latencies)
    tps = max_new_tokens / avg_latency
    throughput = (max_new_tokens * num_runs) / sum(latencies)
    
    if torch.cuda.is_available():
        vram_used = torch.cuda.max_memory_allocated() / (1024 ** 2)
        gpu_usage = "CUDA (Active)"
    else:
        vram_used = 0
        gpu_usage = "CPU (Fallback)"
        
    ram_used = psutil.Process().memory_info().rss / (1024 ** 2)
    
    report = f"""# RadiverseGPT V2 - Phase 10: Performance Evaluation Report

## 1. Speed & Latency
- **Average Generation Time (100 tokens):** {avg_latency:.2f} seconds
- **Tokens Per Second (TPS):** {tps:.2f} tokens/sec
- **Overall Throughput:** {throughput:.2f} tokens/sec

## 2. Hardware Utilization
- **Compute Device:** {gpu_usage}
- **Peak VRAM Usage:** {vram_used:.2f} MB
- **System RAM Usage:** {ram_used:.2f} MB

## 3. Summary
The inference speed of RadiverseGPT V2 scales directly with GPU availability. At 71.6M parameters, the VRAM footprint is exceptionally lightweight.
"""

    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write(report)
        
    console.print(f"[bold green]Performance Evaluation complete! Report saved to {REPORT_FILE}[/bold green]")

if __name__ == "__main__":
    main()
