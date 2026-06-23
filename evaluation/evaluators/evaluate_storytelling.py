import sys
import json
import re
from pathlib import Path
from collections import Counter
import textstat
from rich.console import Console
from rich.progress import track

def measure_repetition(text):
    """Detect repetitive n-gram loops (penalty for plot consistency)."""
    words = text.lower().split()
    if len(words) < 10:
        return 1.0 # 100% repetitive
        
    # Count trigrams
    trigrams = [" ".join(words[i:i+3]) for i in range(len(words)-2)]
    if not trigrams:
        return 0.0
        
    unique_trigrams = set(trigrams)
    repetition_ratio = 1.0 - (len(unique_trigrams) / len(trigrams))
    return repetition_ratio

def extract_named_entities(text):
    """Heuristic for Character Consistency: Capitalized words inside sentences."""
    # Find words starting with capital letters that aren't at the beginning of a sentence
    words = text.split()
    entities = []
    for i in range(1, len(words)):
        # If the previous word doesn't end with sentence-ending punctuation
        if not re.search(r'[.!?]$', words[i-1]):
            # If current word is capitalized and alphabetic
            clean_word = re.sub(r'[^a-zA-Z]', '', words[i])
            if clean_word.istitle() and len(clean_word) > 1:
                entities.append(clean_word)
    return set(entities)

def evaluate_story(text):
    # 1. Ending Quality (0-10)
    ending_score = 0
    clean_text = text.strip()
    if clean_text:
        # Check if the very last character is proper terminal punctuation
        if clean_text[-1] in ['.', '!', '?', '"', "'"]:
            ending_score += 6
        # Bonus for concluding narrative words in the last 20 words
        last_words = " ".join(clean_text.split()[-20:]).lower()
        if any(word in last_words for word in ['finally', 'learned', 'happy', 'ever', 'after', 'decided', 'never', 'always']):
            ending_score += 4
            
    # 2. Plot Consistency (0-10)
    # Heavy penalty for n-gram loops
    rep_ratio = measure_repetition(text)
    # If 50% of the text is repeated trigrams, score is 0. If 0%, score is 10.
    plot_score = max(0.0, 10.0 - (rep_ratio * 20))
    
    # 3. Character Consistency (0-10)
    char_score = 5.0 # Base score
    entities = extract_named_entities(text)
    pronouns = len(re.findall(r'\b(he|she|it|they|his|her|their|them)\b', text, re.IGNORECASE))
    
    # If we have named entities AND pronouns, we assume character consistency is decent
    if len(entities) > 0:
        char_score += min(3.0, len(entities))
    if pronouns > 5:
        char_score += 2.0
        
    char_score = min(10.0, char_score)
    
    # 4. Story Coherence (0-10)
    coherence_score = 5.0
    transitions = len(re.findall(r'\b(then|however|suddenly|after|before|because|although|meanwhile|but|so)\b', text, re.IGNORECASE))
    # Add points for transitions
    coherence_score += min(3.0, transitions * 0.5)
    
    # Use readability as a proxy for structural coherence
    try:
        readability = textstat.flesch_reading_ease(text)
        if 50 < readability < 100:
            coherence_score += 2.0
        elif readability < 30: # Gibberish or overly complex
            coherence_score -= 2.0
    except:
        pass
        
    coherence_score = max(0.0, min(10.0, coherence_score))
    
    # Overall Score
    overall_score = (ending_score + plot_score + char_score + coherence_score) / 4.0
    
    # Detect Failure Patterns
    failures = []
    if rep_ratio > 0.3:
        failures.append("Repetitive Text Loops")
    if ending_score < 5:
        failures.append("Abrupt/Cut-off Ending")
    if len(entities) == 0 and pronouns < 3:
        failures.append("Lack of Characters/Subjects")
        
    return {
        "coherence": coherence_score,
        "character": char_score,
        "plot": plot_score,
        "ending": ending_score,
        "overall": overall_score,
        "failures": failures
    }

def main():
    console = Console()
    
    SAMPLES_FILE = Path("e:/radiverse_gpt_v2/evaluation/generated_outputs/stories/samples.json")
    REPORT_FILE = Path("e:/radiverse_gpt_v2/evaluation/reports/storytelling_report.md")
    
    if not SAMPLES_FILE.exists():
        console.print("[red]Samples file not found. Run generate_stories.py first.[/red]")
        sys.exit(1)
        
    with open(SAMPLES_FILE, 'r', encoding='utf-8') as f:
        samples = json.load(f)
        
    console.print("[cyan]Evaluating Storytelling Metrics...[/cyan]")
    
    total_coherence = 0
    total_char = 0
    total_plot = 0
    total_ending = 0
    total_overall = 0
    
    failure_counter = Counter()
    
    best_story = None
    best_score = -float('inf')
    
    worst_story = None
    worst_score = float('inf')
    
    for sample in track(samples, description="Scoring Narratives"):
        text = sample['generated_text']
        metrics = evaluate_story(text)
        
        sample.update(metrics)
        
        total_coherence += metrics['coherence']
        total_char += metrics['character']
        total_plot += metrics['plot']
        total_ending += metrics['ending']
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
    
    report = f"""# RadiverseGPT V2 - Phase 3: Storytelling Evaluation Report

## 1. Evaluation Summary
- **Total Stories Evaluated:** {N}
- **Average Coherence Score:** {total_coherence/N:.2f} / 10
- **Average Character Consistency:** {total_char/N:.2f} / 10
- **Average Plot Consistency:** {total_plot/N:.2f} / 10
- **Average Ending Quality:** {total_ending/N:.2f} / 10
- **OVERALL STORYTELLING SCORE:** {total_overall/N:.2f} / 10

## 2. Common Failure Patterns
"""
    if not failure_counter:
        report += "- **None**: Model exhibited zero narrative failure patterns!\n"
    else:
        for pattern, count in failure_counter.most_common():
            report += f"- **{pattern}**: {count} stories affected ({(count/N)*100:.1f}%)\n"
            
    report += f"""
---

## 3. Best Performing Story
**Prompt:** {best_story['prompt']}
**Overall Score:** {best_story['overall']:.2f}/10
- Coherence: {best_story['coherence']:.1f}/10 | Character: {best_story['character']:.1f}/10 | Plot: {best_story['plot']:.1f}/10 | Ending: {best_story['ending']:.1f}/10
**Generated Text:**
> {best_story['generated_text']}

---

## 4. Worst Performing Story
**Prompt:** {worst_story['prompt']}
**Overall Score:** {worst_story['overall']:.2f}/10
- Coherence: {worst_story['coherence']:.1f}/10 | Character: {worst_story['character']:.1f}/10 | Plot: {worst_story['plot']:.1f}/10 | Ending: {worst_story['ending']:.1f}/10
**Generated Text:**
> {worst_story['generated_text']}
"""

    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write(report)
        
    console.print(f"[bold green]Storytelling Evaluation complete! Report saved to {REPORT_FILE}[/bold green]")

if __name__ == "__main__":
    main()
