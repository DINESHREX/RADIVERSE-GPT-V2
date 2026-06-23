import sys
import json
import re
from pathlib import Path
from collections import Counter

import nltk
from rich.console import Console
from rich.progress import track

# Ensure NLTK resources are available
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('tokenizers/punkt_tab')
    nltk.data.find('taggers/averaged_perceptron_tagger')
    nltk.data.find('taggers/averaged_perceptron_tagger_eng')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    nltk.download('averaged_perceptron_tagger_eng', quiet=True)

def measure_novelty(text):
    """Novelty measured by Lexical Diversity (Type-Token Ratio)"""
    words = [word.lower() for word in re.findall(r'\b[a-zA-Z]+\b', text)]
    if not words:
        return 0.0
    
    unique_words = set(words)
    ttr = len(unique_words) / len(words)
    
    # Scale TTR to 0-10. Normal TTR is around 0.4 - 0.7 for short stories.
    # We map 0.3 -> 0, and 0.7 -> 10
    score = ((ttr - 0.3) / 0.4) * 10.0
    return max(0.0, min(10.0, score)), ttr

def measure_imagination(text):
    """Imagination measured by Descriptive Density (Adjectives & Adverbs)"""
    words = nltk.word_tokenize(text)
    if not words:
        return 0.0
        
    pos_tags = nltk.pos_tag(words)
    
    # Count Adjectives (JJ, JJR, JJS) and Adverbs (RB, RBR, RBS)
    descriptive_tags = {'JJ', 'JJR', 'JJS', 'RB', 'RBR', 'RBS'}
    descriptive_words = [word for word, tag in pos_tags if tag in descriptive_tags]
    
    density = len(descriptive_words) / len(words)
    
    # Scale Density to 0-10. Normal density is ~10-15%. 
    # We map 0.05 -> 0, and 0.20 -> 10
    score = ((density - 0.05) / 0.15) * 10.0
    return max(0.0, min(10.0, score)), density

def evaluate_creative_story(text):
    novelty_score, ttr = measure_novelty(text)
    imagination_score, density = measure_imagination(text)
    
    overall_score = (novelty_score + imagination_score) / 2.0
    
    failures = []
    if ttr < 0.35:
        failures.append("Vocabulary Collapse (Extreme Repetition)")
    if density < 0.08:
        failures.append("Vanilla Text (Lack of Descriptions)")
    if ttr > 0.85:
        failures.append("Word Salad (Zero Coherence/Excessive Randomness)")
        
    return {
        "novelty": novelty_score,
        "imagination": imagination_score,
        "overall": overall_score,
        "ttr": ttr,
        "density": density,
        "failures": failures
    }

def main():
    console = Console()
    
    SAMPLES_FILE = Path("e:/radiverse_gpt_v2/evaluation/generated_outputs/creativity/samples.json")
    REPORT_FILE = Path("e:/radiverse_gpt_v2/evaluation/reports/creativity_report.md")
    
    if not SAMPLES_FILE.exists():
        console.print("[red]Samples file not found. Run generate_creativity.py first.[/red]")
        sys.exit(1)
        
    with open(SAMPLES_FILE, 'r', encoding='utf-8') as f:
        samples = json.load(f)
        
    console.print("[cyan]Evaluating Creativity Metrics...[/cyan]")
    
    total_novelty = 0
    total_imagination = 0
    total_overall = 0
    
    failure_counter = Counter()
    
    best_story = None
    best_score = -float('inf')
    
    worst_story = None
    worst_score = float('inf')
    
    for sample in track(samples, description="Scoring Novelty & Imagination"):
        text = sample['generated_text']
        metrics = evaluate_creative_story(text)
        
        sample.update(metrics)
        
        total_novelty += metrics['novelty']
        total_imagination += metrics['imagination']
        total_overall += metrics['overall']
        
        for failure in metrics['failures']:
            failure_counter[failure] += 1
            
        if metrics['overall'] > best_score:
            best_score = metrics['overall']
            best_story = sample
            
        if metrics['overall'] < worst_score:
            worst_score = metrics['overall']
            worst_story = sample

    N = len(samples)
    
    report = f"""# RadiverseGPT V2 - Phase 4: Creativity Evaluation Report

## 1. Evaluation Summary
- **Total Stories Evaluated:** {N}
- **Average Novelty Score:** {total_novelty/N:.2f} / 10
- **Average Imagination Score:** {total_imagination/N:.2f} / 10
- **OVERALL CREATIVITY SCORE:** {total_overall/N:.2f} / 10

## 2. Common Failure Patterns
"""
    if not failure_counter:
        report += "- **None**: Model exhibited balanced creative outputs!\n"
    else:
        for pattern, count in failure_counter.most_common():
            report += f"- **{pattern}**: {count} stories affected ({(count/N)*100:.1f}%)\n"
            
    report += f"""
---

## 3. Best Creative Story
**Prompt:** {best_story['prompt']}
**Overall Creativity Score:** {best_story['overall']:.2f}/10
- Novelty: {best_story['novelty']:.1f}/10 (TTR: {best_story['ttr']:.2f}) | Imagination: {best_story['imagination']:.1f}/10 (Descriptive Density: {best_story['density']:.2f})
**Generated Text:**
> {best_story['generated_text']}

---

## 4. Worst Creative Story
**Prompt:** {worst_story['prompt']}
**Overall Creativity Score:** {worst_story['overall']:.2f}/10
- Novelty: {worst_story['novelty']:.1f}/10 (TTR: {worst_story['ttr']:.2f}) | Imagination: {worst_story['imagination']:.1f}/10 (Descriptive Density: {worst_story['density']:.2f})
**Generated Text:**
> {worst_story['generated_text']}
"""

    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write(report)
        
    console.print(f"[bold green]Creativity Evaluation complete! Report saved to {REPORT_FILE}[/bold green]")

if __name__ == "__main__":
    main()
