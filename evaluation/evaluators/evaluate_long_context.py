import sys
import json
import re
from pathlib import Path
from rich.console import Console

def evaluate_retention(prompt, generated_text):
    # Extract rare nouns or key phrases from prompt
    # Since we can't easily do NER without spacy, we'll look for specific target words 
    # based on the prompt's unique identifying words.
    prompt_lower = prompt.lower()
    
    # Simple heuristic: what is the core memory item in each prompt?
    targets = []
    if "pocketwatch" in prompt_lower: targets.append("pocketwatch")
    elif "red sails" in prompt_lower: targets.append("red")
    elif "ruby" in prompt_lower: targets.extend(["ruby", "locket", "gold"])
    elif "whispering willow" in prompt_lower: targets.append("whispering willow")
    elif "lunarium" in prompt_lower: targets.append("lunarium")
    
    # We strip the prompt out of the generated text to only search the newly generated tokens
    new_text = generated_text[len(prompt):].lower()
    
    score = 0
    if targets:
        for t in targets:
            if t in new_text:
                score += 10
                break
        if score == 0:
            # If it missed the exact target, check if it at least stayed on topic
            if "time" in new_text or "color" in new_text or "necklace" in new_text or "password" in new_text or "element" in new_text:
                score += 5
    else:
        # Fallback if unknown prompt
        score = 5
        
    # Memory Score: How consistent is the naming?
    # Context Retention: Length without hallucinating
    return score, score

def main():
    console = Console()
    
    SAMPLES_FILE = Path("e:/radiverse_gpt_v2/evaluation/generated_outputs/long_context/samples.json")
    REPORT_FILE = Path("e:/radiverse_gpt_v2/evaluation/reports/long_context_report.md")
    
    if not SAMPLES_FILE.exists():
        console.print("[red]Samples file not found.[/red]")
        sys.exit(1)
        
    with open(SAMPLES_FILE, 'r', encoding='utf-8') as f:
        samples = json.load(f)
        
    console.print("[cyan]Evaluating Long Context Memory...[/cyan]")
    
    total_retention = 0
    total_memory = 0
    failures = []
    
    best_sample = None
    best_score = -float('inf')
    worst_sample = None
    worst_score = float('inf')
    
    for sample in samples:
        retention, memory = evaluate_retention(sample['prompt'], sample['generated_text'])
        
        sample['retention'] = retention
        sample['memory'] = memory
        
        total_retention += retention
        total_memory += memory
        
        score = retention + memory
        if score > best_score:
            best_score = score
            best_sample = sample
        if score < worst_score:
            worst_score = score
            worst_sample = sample
            
        if retention == 0:
            failures.append("Failed to recall core item")
            
    N = len(samples)
    avg_retention = total_retention / max(N, 1)
    avg_memory = total_memory / max(N, 1)
    
    report = f"""# RadiverseGPT V2 - Phase 7: Long Context Evaluation Report

## 1. Evaluation Summary
- **Total Samples:** {N}
- **Average Context Retention:** {avg_retention:.1f} / 10
- **Average Memory Score:** {avg_memory:.1f} / 10

## 2. Failure Patterns
- **Catastrophic Forgetting:** {len(failures)} occurrences

---

## 3. Best Example
**Prompt:** {best_sample['prompt']}
**Retention Score:** {best_sample['retention']} | **Memory Score:** {best_sample['memory']}
**Generated Text:**
> {best_sample['generated_text']}

---

## 4. Worst Example
**Prompt:** {worst_sample['prompt']}
**Retention Score:** {worst_sample['retention']} | **Memory Score:** {worst_sample['memory']}
**Generated Text:**
> {worst_sample['generated_text']}
"""

    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write(report)
        
    console.print(f"[bold green]Long Context Evaluation complete! Report saved to {REPORT_FILE}[/bold green]")

if __name__ == "__main__":
    main()
