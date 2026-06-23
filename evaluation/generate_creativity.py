import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json
import torch
from tokenizers import Tokenizer
from rich.console import Console
from rich.progress import Progress

import config
from model.radiverse_gpt import RadiverseGPT

def generate(model, input_ids, max_new_tokens, temperature=1.0, top_k=50):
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
    
    # Paths
    PROMPTS_FILE = Path("evaluation/prompts/creativity_prompts.json")
    OUTPUT_FILE = Path("evaluation/generated_outputs/creativity/samples.json")
    CHECKPOINT_PATH = Path("checkpoints/best_model.pt")
    
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    # Load Prompts
    with open(PROMPTS_FILE, 'r', encoding='utf-8') as f:
        prompts = json.load(f)
        
    # Load Tokenizer
    console.print("[cyan]Loading Tokenizer...[/cyan]")
    tokenizer = Tokenizer.from_file(str(config.TOKENIZER_PATH))
    
    # Load Model
    console.print(f"[cyan]Loading Model from {CHECKPOINT_PATH}...[/cyan]")
    model = RadiverseGPT(verbose=False).to(config.DEVICE)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    samples = []
    
    with Progress() as progress:
        task = progress.add_task("[green]Generating Highly Creative Stories (Temp=1.0)...", total=len(prompts) * 2)
        
        for prompt_text in prompts:
            input_ids = tokenizer.encode(prompt_text).ids
            input_tensor = torch.tensor([input_ids], dtype=torch.long, device=config.DEVICE)
            
            for variation in range(2):
                output_ids = generate(
                    model=model, 
                    input_ids=input_tensor, 
                    max_new_tokens=300, 
                    temperature=1.0, 
                    top_k=50
                )
                
                generated_text = tokenizer.decode(output_ids[0].tolist())
                
                samples.append({
                    "prompt": prompt_text,
                    "generated_text": generated_text,
                    "variation": variation + 1
                })
                
                # Save Outputs incrementally
                with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
                    json.dump(samples, f, indent=4)
                    
                progress.advance(task)
                
    console.print(f"[bold green]Successfully generated {len(samples)} creative stories to {OUTPUT_FILE}[/bold green]")

if __name__ == "__main__":
    main()
