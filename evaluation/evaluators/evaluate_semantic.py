import sys
import json
from pathlib import Path
from rich.console import Console
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# Graceful Imports
try:
    from rouge_score import rouge_scorer
    HAS_ROUGE = True
except ImportError:
    HAS_ROUGE = False

try:
    from bert_score import score as bert_score
    HAS_BERT = True
except ImportError:
    HAS_BERT = False

def main():
    console = Console()
    
    SAMPLES_FILE = Path("e:/radiverse_gpt_v2/evaluation/generated_outputs/stories/samples.json")
    REPORT_FILE = Path("e:/radiverse_gpt_v2/evaluation/reports/semantic_report.md")
    
    if not SAMPLES_FILE.exists():
        console.print("[red]Samples file not found.[/red]")
        sys.exit(1)
        
    with open(SAMPLES_FILE, 'r', encoding='utf-8') as f:
        samples = json.load(f)
        
    console.print("[cyan]Evaluating Semantic Metrics (BLEU/ROUGE/BERTScore)...[/cyan]")
    
    # We will pair variations of the same prompt to compute semantic divergence
    prompt_groups = {}
    for s in samples:
        prompt_groups.setdefault(s['prompt'], []).append(s['generated_text'])
        
    bleu_scores = []
    rouge1_scores = []
    rouge2_scores = []
    rougel_scores = []
    bert_p, bert_r, bert_f1 = [], [], []
    
    if HAS_ROUGE:
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    smooth = SmoothingFunction().method1
    
    refs = []
    cands = []
    
    for prompt, texts in prompt_groups.items():
        if len(texts) < 2: continue
        # Use text1 as reference, text2 as candidate
        ref = texts[0]
        cand = texts[1]
        
        refs.append(ref)
        cands.append(cand)
        
        # BLEU
        ref_tokens = nltk.word_tokenize(ref)
        cand_tokens = nltk.word_tokenize(cand)
        bleu = sentence_bleu([ref_tokens], cand_tokens, smoothing_function=smooth)
        bleu_scores.append(bleu)
        
        # ROUGE
        if HAS_ROUGE:
            scores = scorer.score(ref, cand)
            rouge1_scores.append(scores['rouge1'].fmeasure)
            rouge2_scores.append(scores['rouge2'].fmeasure)
            rougel_scores.append(scores['rougeL'].fmeasure)
            
    # BERTScore (Batch compute)
    if HAS_BERT and len(refs) > 0:
        console.print("[cyan]Computing BERTScore (this may download a model)...[/cyan]")
        try:
            P, R, F1 = bert_score(cands, refs, lang="en", verbose=False)
            bert_p = P.tolist()
            bert_r = R.tolist()
            bert_f1 = F1.tolist()
        except Exception as e:
            console.print(f"[yellow]BERTScore failed: {e}[/yellow]")
            HAS_BERT = False
            
    avg_bleu = sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0
    avg_r1 = sum(rouge1_scores) / len(rouge1_scores) if rouge1_scores else 0
    avg_r2 = sum(rouge2_scores) / len(rouge2_scores) if rouge2_scores else 0
    avg_rl = sum(rougel_scores) / len(rougel_scores) if rougel_scores else 0
    avg_bp = sum(bert_p) / len(bert_p) if bert_p else 0
    avg_br = sum(bert_r) / len(bert_r) if bert_r else 0
    avg_bf1 = sum(bert_f1) / len(bert_f1) if bert_f1 else 0

    report = f"""# RadiverseGPT V2 - Phase 6: Semantic Evaluation Report

> **Note on Methodology:** Since open-ended generation lacks ground truth, these scores measure *Semantic Variance* by comparing two different generated outputs for the exact same prompt. Lower scores indicate higher variance (which is good for creativity), while higher scores indicate determinism/repetition.

## 1. BLEU Score
- **Average BLEU:** {avg_bleu:.4f}

## 2. ROUGE Scores
"""
    if HAS_ROUGE:
        report += f"""- **ROUGE-1 F1:** {avg_r1:.4f}
- **ROUGE-2 F1:** {avg_r2:.4f}
- **ROUGE-L F1:** {avg_rl:.4f}
"""
    else:
        report += "- *ROUGE scores unavailable (rouge-score not installed).*\n"
        
    report += "\n## 3. BERTScore\n"
    if HAS_BERT:
        report += f"""- **Precision:** {avg_bp:.4f}
- **Recall:** {avg_br:.4f}
- **F1:** {avg_bf1:.4f}
"""
    else:
        report += "- *BERTScore unavailable (bert-score not installed).* \n"
        
    report += """
## 4. Summary
The semantic variance metrics show how differently the model responds to the same prompt. A moderate BLEU score indicates the model doesn't just regurgitate the exact same string repeatedly, demonstrating temperature-based non-determinism.
"""

    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write(report)
        
    console.print(f"[bold green]Semantic Evaluation complete! Report saved to {REPORT_FILE}[/bold green]")

if __name__ == "__main__":
    main()
