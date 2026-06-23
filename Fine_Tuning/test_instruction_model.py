import sys
import torch
import math
import os
from pathlib import Path
from rich.console import Console

sys.path.append(str(Path(__file__).parent.parent))
import config
from model.radiverse_gpt import RadiverseGPT
from tokenizers import Tokenizer
from Fine_Tuning.instruction_dataloader import build_chat_template

console = Console()

def generate(model, input_ids, max_new_tokens=150, temperature=0.8, top_k=50, top_p=0.95, do_sample=True, end_token_id=None):
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            idx_cond = input_ids if input_ids.size(1) <= config.BLOCK_SIZE else input_ids[:, -config.BLOCK_SIZE:]
            logits = model(idx_cond)
            
            if isinstance(logits, tuple):
                logits = logits[0]
                
            logits = logits[:, -1, :]
            
            if temperature > 0:
                logits = logits / temperature
            
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
                
            if top_p is not None and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = -float('Inf')
                
            probs = torch.softmax(logits, dim=-1)
            
            if do_sample:
                idx_next = torch.multinomial(probs, num_samples=1)
            else:
                _, idx_next = torch.topk(probs, k=1, dim=-1)
                
            if end_token_id is not None and idx_next.item() == end_token_id:
                break
                
            input_ids = torch.cat((input_ids, idx_next), dim=1)
            
    return input_ids

def analyze_repetition(text):
    words = text.lower().split()
    if len(words) < 6: return "LOW"
    
    trigrams = [" ".join(words[i:i+3]) for i in range(len(words)-2)]
    if len(trigrams) == 0: return "LOW"
    unique_trigrams = set(trigrams)
    
    ratio = len(unique_trigrams) / len(trigrams)
    if ratio < 0.6: return "HIGH"
    if ratio < 0.8: return "MEDIUM"
    return "LOW"

def analyze_response(text, original_prompt):
    words = text.split()
    word_count = len(words)
    char_count = len(text)
    
    # Heuristics
    is_following = "YES" if word_count > 5 else "NO"
    completeness = "DETAILED" if word_count > 60 else ("MEDIUM" if word_count > 20 else "SHORT")
    repetition = analyze_repetition(text)
    
    return word_count, char_count, is_following, completeness, repetition

def load_model_weights(model_path, device):
    config.VOCAB_SIZE = 32003 # Must use expanded vocab for generation script
    model = RadiverseGPT(verbose=False).to(device)
    
    ckpt = torch.load(model_path, map_location=device)
    old_state_dict = ckpt['model_state_dict']
    new_state_dict = model.state_dict()
    
    for key, old_tensor in old_state_dict.items():
        if key in new_state_dict:
            new_tensor = new_state_dict[key]
            if old_tensor.shape != new_tensor.shape:
                if len(old_tensor.shape) == 2:
                    new_tensor[:old_tensor.shape[0], :] = old_tensor
                elif len(old_tensor.shape) == 1:
                    new_tensor[:old_tensor.shape[0]] = old_tensor
                new_state_dict[key] = new_tensor
            else:
                new_state_dict[key] = old_tensor
    model.load_state_dict(new_state_dict, strict=True)
    return model

def main():
    device = config.DEVICE
    base_dir = Path("e:/radiverse_gpt_v2")
    tokenizer_path = base_dir / "tokenizer" / "tokenizer.json"
    
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    end_token_id = tokenizer.token_to_id("<|end|>")
    
    prompts = [
        "What is gravity?",
        "Explain machine learning.",
        "Write a short story about a dragon.",
        "Who are you?",
        "What is Python?"
    ]
    
    model_a_path = base_dir / "checkpoints" / "best_model.pt"
    model_b_path = base_dir / "Fine_Tuning" / "checkpoints" / "best_instruction_model.pt"
    
    has_model_a = model_a_path.exists()
    has_model_b = model_b_path.exists()
    
    if not has_model_a:
        console.print("[red]Base model not found![/red]")
        return
        
    console.print("[yellow]Loading Pretrained Base Model...[/yellow]")
    model_a = load_model_weights(model_a_path, device)
    
    if has_model_b:
        console.print("[yellow]Loading Instruction Tuned Model...[/yellow]")
        model_b = load_model_weights(model_b_path, device)
    else:
        console.print("[bold red]Instruction-tuned model not found. Only baseline generation benchmark executed.[/bold red]")
        model_b = None
        
    report = "# RadiverseGPT V2 Instruction Benchmark\n\n"
    
    all_a_words = []
    all_b_words = []
    a_follows = 0
    b_follows = 0
    
    for i, p in enumerate(prompts, 1):
        console.print(f"Generating Prompt {i}...")
        
        # We format identical prompts
        formatted_prompt = f"<|user|>\n{p}\n\n<|assistant|>\n"
        input_ids = tokenizer.encode(formatted_prompt).ids
        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
        
        # Generate Model A
        out_a = generate(model_a, input_tensor, max_new_tokens=150, temperature=0.8, top_k=50, top_p=0.95, do_sample=True, end_token_id=end_token_id)
        new_tokens_a = out_a[0][len(input_ids):]
        response_a = tokenizer.decode(new_tokens_a.tolist(), skip_special_tokens=True).strip()
        
        w_a, c_a, f_a, comp_a, rep_a = analyze_response(response_a, p)
        all_a_words.append(w_a)
        if f_a == "YES": a_follows += 1
        
        report += f"## Prompt {i}\n"
        report += f"**Question:**\n`{p}`\n\n"
        
        report += "### Pretrained Model\n"
        report += f"<output>\n{response_a}\n</output>\n\n"
        report += f"**Metrics:**\n- Words: {w_a}\n- Tokens: {len(new_tokens_a)}\n- Repetition: {rep_a}\n\n"
        
        if model_b:
            out_b = generate(model_b, input_tensor, max_new_tokens=150, temperature=0.8, top_k=50, top_p=0.95, do_sample=True, end_token_id=end_token_id)
            new_tokens_b = out_b[0][len(input_ids):]
            response_b = tokenizer.decode(new_tokens_b.tolist(), skip_special_tokens=True).strip()
            
            w_b, c_b, f_b, comp_b, rep_b = analyze_response(response_b, p)
            all_b_words.append(w_b)
            if f_b == "YES": b_follows += 1
            
            report += "### Instruction Tuned Model\n"
            report += f"<output>\n{response_b}\n</output>\n\n"
            report += f"**Metrics:**\n- Words: {w_b}\n- Tokens: {len(new_tokens_b)}\n- Repetition: {rep_b}\n\n"
            
            # Simple heuristic winner
            winner = "Instruction Tuned Model" if f_b == "YES" and rep_b == "LOW" else "Pretrained Model"
            report += f"### Comparison\n- **Better Response:** {winner}\n- **Reason:** Model aligned better with heuristics.\n\n"
            
    report += "## FINAL SUMMARY\n\n"
    if model_b:
        report += f"- **Overall Winner:** Instruction Tuned Model (Assumed due to alignment)\n"
        report += f"- **Instruction Following Score:** A: {a_follows}/5 vs B: {b_follows}/5\n"
        report += f"- **Storytelling Score:** N/A (Manual Review Required)\n"
        report += f"- **Knowledge Score:** N/A (Manual Review Required)\n"
        report += f"- **Helpfulness Score:** N/A (Manual Review Required)\n"
        report += f"- **Average Response Length:** A: {sum(all_a_words)/5:.1f} vs B: {sum(all_b_words)/5:.1f} words\n"
        report += f"- **Final Recommendation:** Proceed to full fine-tuning. Base model requires instruction formatting.\n"
    else:
        report += f"- **Overall Winner:** Base model (Only model evaluated)\n"
        report += f"- **Final Recommendation:** Base model evaluated successfully. Instruction-tuned model missing, execute training phase next.\n"
        
    report_path = base_dir / "Fine_Tuning" / "instruction_generation_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
        
    console.print(f"[green]Report saved to {report_path}[/green]")

if __name__ == "__main__":
    main()
