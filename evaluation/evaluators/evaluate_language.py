import sys
import json
import re
from pathlib import Path
from collections import Counter
import textstat
from spellchecker import SpellChecker
from rich.console import Console
from rich.progress import track

def extract_grammar_errors(text, spell):
    errors = []
    
    # 1. Spelling Errors
    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    misspelled = spell.unknown(words)
    for word in misspelled:
        errors.append("Spelling Error")
        
    # 2. Capitalization Errors (Sentence starts with lowercase)
    sentences = re.split(r'[.!?]\s+', text)
    for s in sentences:
        if len(s) > 0 and s[0].islower():
            errors.append("Capitalization Error")
            
    # 3. Punctuation Spacing Errors (e.g. "word , word" or "word.Word")
    if re.search(r'\s+[,.!?;:]', text):
        errors.append("Punctuation Spacing Error")
    if re.search(r'[,.!?;:][a-zA-Z]', text):
        errors.append("Missing Space After Punctuation")
        
    # 4. Repeated Words (e.g. "the the")
    if re.search(r'\b(\w+)\s+\1\b', text, re.IGNORECASE):
        errors.append("Repeated Word Error")
        
    return errors

def main():
    console = Console()
    
    SAMPLES_FILE = Path("e:/radiverse_gpt_v2/evaluation/generated_outputs/grammar/samples.json")
    REPORT_FILE = Path("e:/radiverse_gpt_v2/evaluation/reports/language_report.md")
    
    if not SAMPLES_FILE.exists():
        console.print("[red]Samples file not found. Run generate_samples.py first.[/red]")
        sys.exit(1)
        
    with open(SAMPLES_FILE, 'r', encoding='utf-8') as f:
        samples = json.load(f)
        
    console.print("[cyan]Initializing Python SpellChecker & Rule-Based Grammar Engine...[/cyan]")
    spell = SpellChecker()
    
    total_grammar_errors = 0
    total_words = 0
    total_fluency = 0
    error_counter = Counter()
    
    best_sample = None
    best_score = -float('inf')
    
    worst_sample = None
    worst_score = float('inf')
    
    console.print("[cyan]Evaluating samples...[/cyan]")
    
    for sample in track(samples, description="Analyzing grammar and fluency"):
        text = sample['generated_text']
        
        # Word count
        words = len(text.split())
        total_words += words
        
        # Grammar & Spelling
        found_errors = extract_grammar_errors(text, spell)
        errors = len(found_errors)
        total_grammar_errors += errors
        
        for error_type in found_errors:
            error_counter[error_type] += 1
            
        # Fluency / Readability
        try:
            fluency_score = textstat.flesch_reading_ease(text)
        except Exception:
            fluency_score = 0
            
        total_fluency += fluency_score
        
        # Calculate a combined metric to find best/worst
        error_rate = (errors / max(words, 1)) * 100
        combined_score = fluency_score - (error_rate * 10) 
        
        sample['grammar_errors'] = errors
        sample['error_rate'] = error_rate
        sample['fluency_score'] = fluency_score
        sample['combined_score'] = combined_score
        
        if combined_score > best_score:
            best_score = combined_score
            best_sample = sample
            
        if combined_score < worst_score:
            worst_score = combined_score
            worst_sample = sample

    # Compile Averages
    avg_fluency = total_fluency / len(samples)
    avg_error_rate = (total_grammar_errors / max(total_words, 1)) * 100
    avg_grammar_score = max(0, 100 - avg_error_rate * 5) # Scale to 100 based on error rate
    
    # Generate Markdown Report
    report = f"""# RadiverseGPT V2 - Phase 2: Grammar & Fluency Evaluation Report

## 1. Evaluation Summary
- **Total Samples Evaluated:** {len(samples)}
- **Total Words Generated:** {total_words}
- **Average Grammar & Spelling Score:** {avg_grammar_score:.2f} / 100
- **Average Fluency (Flesch Reading Ease):** {avg_fluency:.2f} / 100
- **Total Structural Errors Detected:** {total_grammar_errors}
- **Average Errors per 100 Words:** {avg_error_rate:.2f}

## 2. Most Common Grammar & Structural Errors
"""
    if not error_counter:
        report += "- No major structural errors detected!\n"
    else:
        for rule, count in error_counter.most_common(5):
            report += f"- **{rule}**: {count} occurrences\n"
        
    report += f"""
## 3. Best Performing Sample
**Prompt:** {best_sample['prompt']}
**Metrics:** Fluency: {best_sample['fluency_score']:.2f} | Errors: {best_sample['grammar_errors']}
**Generated Text:**
> {best_sample['generated_text']}

---

## 4. Worst Performing Sample
**Prompt:** {worst_sample['prompt']}
**Metrics:** Fluency: {worst_sample['fluency_score']:.2f} | Errors: {worst_sample['grammar_errors']}
**Generated Text:**
> {worst_sample['generated_text']}
"""

    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write(report)
        
    console.print(f"[bold green]Evaluation complete! Report saved to {REPORT_FILE}[/bold green]")

if __name__ == "__main__":
    main()
