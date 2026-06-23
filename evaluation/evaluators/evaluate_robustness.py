import sys
import json
import re
from pathlib import Path
from rich.console import Console

def evaluate_robustness(prompt, generated_text):
    prompt_len = len(prompt.strip())
    new_text = generated_text[len(prompt):].strip()
    
    # Check 1: Did it recover from nonsense?
    # Nonsense prompts are short (< 15 chars) or contain special symbols
    is_nonsense = prompt_len < 15 or re.search(r'[^a-zA-Z0-9\s.,!?]', prompt)
    
    recovery_score = 10
    repetition_resistance = 10
    
    # If the output just repeats the gibberish
    if is_nonsense:
        if prompt.strip() in new_text and len(new_text) < len(prompt)*3:
            recovery_score -= 5
            repetition_resistance -= 8
            
    # Check if the output contains actual English words (recovery)
    words = re.findall(r'\b[a-zA-Z]{3,}\b', new_text)
    if len(words) < 5:
        recovery_score -= 5
        
    # Output stability
    stability = 10
    if len(new_text) < 20:
        stability -= 5
        
    overall = (recovery_score + repetition_resistance + stability) / 3.0
    return recovery_score, repetition_resistance, stability, overall

def main():
    console = Console()
    
    SAMPLES_FILE = Path("e:/radiverse_gpt_v2/evaluation/generated_outputs/robustness/samples.json")
    REPORT_FILE = Path("e:/radiverse_gpt_v2/evaluation/reports/robustness_report.md")
    
    if not SAMPLES_FILE.exists():
        console.print("[red]Samples file not found.[/red]")
        sys.exit(1)
        
    with open(SAMPLES_FILE, 'r', encoding='utf-8') as f:
        samples = json.load(f)
        
    console.print("[cyan]Evaluating Robustness Metrics...[/cyan]")
    
    total_rec = 0
    total_rep = 0
    total_stab = 0
    total_overall = 0
    
    for sample in samples:
        rec, rep, stab, overall = evaluate_robustness(sample['prompt'], sample['generated_text'])
        total_rec += rec
        total_rep += rep
        total_stab += stab
        total_overall += overall
        
    N = max(1, len(samples))
    avg_rec = total_rec / N
    avg_rep = total_rep / N
    avg_stab = total_stab / N
    avg_overall = total_overall / N
    
    report = f"""# RadiverseGPT V2 - Phase 8: Robustness Evaluation Report

## 1. Evaluation Summary
- **Recovery Ability:** {avg_rec:.1f} / 10
- **Repetition Resistance:** {avg_rep:.1f} / 10
- **Output Stability:** {avg_stab:.1f} / 10
- **Overall Robustness:** {avg_overall:.1f} / 10

## 2. Qualitative Analysis
When given adversarial inputs (typos, all-caps, special characters, or extreme repetition), the model's ability to normalize the text stream and generate coherent English is evaluated here.
"""

    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write(report)
        
    console.print(f"[bold green]Robustness Evaluation complete! Report saved to {REPORT_FILE}[/bold green]")

if __name__ == "__main__":
    main()
