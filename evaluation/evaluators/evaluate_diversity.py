import sys
import json
import re
from pathlib import Path
from collections import Counter
from rich.console import Console

def compute_diversity(text):
    words = [w.lower() for w in re.findall(r'\b\w+\b', text)]
    if not words:
        return 0.0, 0.0, 1.0
        
    # Distinct-1
    unigrams = words
    distinct_1 = len(set(unigrams)) / len(unigrams)
    
    # Distinct-2
    bigrams = [" ".join(words[i:i+2]) for i in range(len(words)-1)]
    distinct_2 = len(set(bigrams)) / max(1, len(bigrams))
    
    # Repetition Rate (trigrams that appear more than once)
    trigrams = [" ".join(words[i:i+3]) for i in range(len(words)-2)]
    trigram_counts = Counter(trigrams)
    repeated_trigrams = sum(1 for v in trigram_counts.values() if v > 1)
    repetition_rate = repeated_trigrams / max(1, len(set(trigrams)))
    
    return distinct_1, distinct_2, repetition_rate

def main():
    console = Console()
    
    SAMPLES_FILE = Path("e:/radiverse_gpt_v2/evaluation/generated_outputs/stories/samples.json")
    REPORT_FILE = Path("e:/radiverse_gpt_v2/evaluation/reports/diversity_report.md")
    
    if not SAMPLES_FILE.exists():
        console.print("[red]Samples file not found.[/red]")
        sys.exit(1)
        
    with open(SAMPLES_FILE, 'r', encoding='utf-8') as f:
        samples = json.load(f)
        
    console.print("[cyan]Evaluating Diversity Metrics...[/cyan]")
    
    total_d1 = 0
    total_d2 = 0
    total_rep = 0
    
    best_sample = None
    best_score = -float('inf')
    worst_sample = None
    worst_score = float('inf')
    
    for sample in samples:
        d1, d2, rep = compute_diversity(sample['generated_text'])
        
        # A combined proxy score: higher distinctness and lower repetition is better
        score = (d1 * 10) + (d2 * 10) - (rep * 20)
        
        sample['d1'] = d1
        sample['d2'] = d2
        sample['rep'] = rep
        sample['score'] = score
        
        total_d1 += d1
        total_d2 += d2
        total_rep += rep
        
        if score > best_score:
            best_score = score
            best_sample = sample
        if score < worst_score:
            worst_score = score
            worst_sample = sample
            
    N = len(samples)
    avg_d1 = total_d1 / N
    avg_d2 = total_d2 / N
    avg_rep = total_rep / N
    
    failures = []
    if avg_rep > 0.3: failures.append("High Global Repetition Rate (>30%)")
    if avg_d1 < 0.2: failures.append("Low Lexical Diversity (Distinct-1 < 20%)")
    if not failures: failures.append("None. Model shows healthy vocabulary variance.")
    
    report = f"""# RadiverseGPT V2 - Phase 5: Diversity Evaluation Report

## 1. Evaluation Summary
- **Average Distinct-1:** {avg_d1:.4f}
- **Average Distinct-2:** {avg_d2:.4f}
- **Average Repetition Rate:** {avg_rep:.4f}

## 2. Failure Patterns
"""
    for f in failures:
        report += f"- {f}\n"
        
    report += f"""
---

## 3. Best Sample (Most Diverse)
**Prompt:** {best_sample['prompt']}
**Metrics:** Distinct-1: {best_sample['d1']:.2f} | Distinct-2: {best_sample['d2']:.2f} | Rep Rate: {best_sample['rep']:.2f}
> {best_sample['generated_text']}

---

## 4. Worst Sample (Least Diverse)
**Prompt:** {worst_sample['prompt']}
**Metrics:** Distinct-1: {worst_sample['d1']:.2f} | Distinct-2: {worst_sample['d2']:.2f} | Rep Rate: {worst_sample['rep']:.2f}
> {worst_sample['generated_text']}
"""

    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write(report)
        
    console.print(f"[bold green]Diversity Evaluation complete! Report saved to {REPORT_FILE}[/bold green]")

if __name__ == "__main__":
    main()
