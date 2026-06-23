import torch
import torch.nn as nn
from torch.nn import functional as F
import time
import gc
from dataclasses import dataclass

@dataclass
class GPTConfig:
    vocab_size: int = 32000
    n_embd: int = 512
    n_head: int = 8
    n_layer: int = 12
    block_size: int = 2048

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        
        # Flash attention or efficient attention
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
        return y

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = nn.ModuleDict(dict(
            c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False),
            c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=False),
            act     = nn.GELU()
        ))

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        m = self.mlp.c_fc(self.ln_2(x))
        m = self.mlp.act(m)
        m = self.mlp.c_proj(m)
        x = x + m
        return x

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        pos = torch.arange(0, t, dtype=torch.long, device=device)
        
        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = tok_emb + pos_emb
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        
        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss = None

        return logits, loss

def benchmark():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print("CUDA not available. Benchmarking on CPU (not recommended).")

    block_sizes = [512, 1024, 2048]
    batch_sizes = [1, 2, 4, 8]
    
    results = []
    
    print(f"{'Block Size':<12} | {'Batch Size':<12} | {'Peak VRAM (MB)':<16} | {'Time/Iter (ms)':<16} | {'Tokens/Sec':<12} | {'Status'}")
    print("-" * 90)

    for block_size in block_sizes:
        for batch_size in batch_sizes:
            try:
                # Clean up memory before each run
                gc.collect()
                if device == 'cuda':
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                
                config = GPTConfig(block_size=block_size)
                model = GPT(config).to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

                # Dummy data
                x = torch.randint(0, config.vocab_size, (batch_size, block_size), device=device)
                y = torch.randint(0, config.vocab_size, (batch_size, block_size), device=device)

                # Warmup
                for _ in range(2):
                    optimizer.zero_grad()
                    _, loss = model(x, y)
                    loss.backward()
                    optimizer.step()
                
                if device == 'cuda':
                    torch.cuda.synchronize()
                
                # Benchmark
                num_iters = 5
                start_time = time.time()
                for _ in range(num_iters):
                    optimizer.zero_grad()
                    _, loss = model(x, y)
                    loss.backward()
                    optimizer.step()
                    
                if device == 'cuda':
                    torch.cuda.synchronize()
                
                end_time = time.time()
                
                avg_time_ms = ((end_time - start_time) / num_iters) * 1000
                tokens_per_sec = (batch_size * block_size * num_iters) / (end_time - start_time)
                
                if device == 'cuda':
                    peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
                else:
                    peak_mem = 0
                
                status = "OK"
                
                results.append({
                    'block_size': block_size,
                    'batch_size': batch_size,
                    'peak_mem_mb': peak_mem,
                    'time_ms': avg_time_ms,
                    'tokens_sec': tokens_per_sec,
                    'status': status
                })
                
                print(f"{block_size:<12} | {batch_size:<12} | {peak_mem:<16.2f} | {avg_time_ms:<16.2f} | {tokens_per_sec:<12.2f} | {status}")
                
                # Free memory
                del model, optimizer, x, y, loss
                gc.collect()
                if device == 'cuda':
                    torch.cuda.empty_cache()
                
            except RuntimeError as e:
                if 'out of memory' in str(e).lower() or 'oom' in str(e).lower():
                    status = "OOM"
                    print(f"{block_size:<12} | {batch_size:<12} | {'-':<16} | {'-':<16} | {'-':<12} | {status}")
                    results.append({
                        'block_size': block_size,
                        'batch_size': batch_size,
                        'peak_mem_mb': float('inf'),
                        'time_ms': float('inf'),
                        'tokens_sec': 0,
                        'status': status
                    })
                    if device == 'cuda':
                        torch.cuda.empty_cache()
                else:
                    raise e
                    
    # Generate recommendation based on results
    print("\n" + "="*90)
    print("Recommendation Summary")
    print("="*90)
    
    valid_results = [r for r in results if r['status'] == 'OK']
    if not valid_results:
        print("All configurations resulted in Out Of Memory (OOM) errors.")
        print("Recommendation: Try smaller batch sizes or gradient accumulation.")
        return

    best_throughput_config = max(valid_results, key=lambda x: x['tokens_sec'])
    print(f"Max Throughput Config: Block={best_throughput_config['block_size']}, Batch={best_throughput_config['batch_size']}, Tokens/sec={best_throughput_config['tokens_sec']:.2f}")
    
    print("\nFinal Recommendation:")
    b2048_configs = [r for r in valid_results if r['block_size'] == 2048]
    if b2048_configs:
        best_2048 = max(b2048_configs, key=lambda x: x['tokens_sec'])
        print(f"For max context length (2048): Use Batch Size {best_2048['batch_size']}.")
        print(f"This uses {best_2048['peak_mem_mb']:.2f} MB VRAM and achieves {best_2048['tokens_sec']:.2f} tokens/sec.")
    else:
        b1024_configs = [r for r in valid_results if r['block_size'] == 1024]
        if b1024_configs:
            best_1024 = max(b1024_configs, key=lambda x: x['tokens_sec'])
            print(f"Block size 2048 OOMs. For context length (1024): Use Batch Size {best_1024['batch_size']}.")
            print(f"This uses {best_1024['peak_mem_mb']:.2f} MB VRAM and achieves {best_1024['tokens_sec']:.2f} tokens/sec.")
        else:
            best_512 = max(valid_results, key=lambda x: x['tokens_sec'])
            print(f"Block sizes 1024 and 2048 OOM. For context length (512): Use Batch Size {best_512['batch_size']}.")
            print(f"This uses {best_512['peak_mem_mb']:.2f} MB VRAM and achieves {best_512['tokens_sec']:.2f} tokens/sec.")

if __name__ == '__main__':
    benchmark()
