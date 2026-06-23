import sys
import json
import random
from pathlib import Path
from collections import Counter
import numpy as np

# Ensure we can import config
sys.path.append(str(Path(__file__).parent.parent))
from tokenizers import Tokenizer

def classify_category(instruction, input_text):
    text = (instruction + " " + input_text).lower()
    if any(kw in text for kw in ["story", "once upon", "tale", "narrative", "fiction", "character"]):
        return "Storytelling"
    elif "?" in instruction or any(kw in text for kw in ["what", "who", "where", "when", "why", "how", "explain", "define"]):
        return "QA"
    elif any(kw in text for kw in ["conversation", "chat", "dialogue", "hello", "hi "]):
        return "Conversation"
    elif any(kw in text for kw in ["write", "create", "generate", "summarize", "translate", "list", "code", "make"]):
        return "Instruction Following"
    else:
        return "Other"

def normalize_sample(item, source_file):
    # Default normalized structure
    norm = {"instruction": "", "input": "", "output": ""}
    
    schema_matched = "Unknown"
    
    if "user" in item and "assistant" in item:
        norm["instruction"] = item["user"]
        norm["output"] = item["assistant"]
        schema_matched = "Merged"
    elif "instruction" in item and "context" in item and "response" in item:
        norm["instruction"] = item["instruction"]
        norm["input"] = item["context"]
        norm["output"] = item["response"]
        schema_matched = "Dolly"
    elif "instruction" in item and "response" in item and "context" not in item:
        norm["instruction"] = item["instruction"]
        norm["output"] = item["response"]
        schema_matched = "Stories"
    elif "instruction" in item and "output" in item:
        norm["instruction"] = item["instruction"]
        norm["input"] = item.get("input", "")
        norm["output"] = item["output"]
        schema_matched = "Alpaca"
        
    return norm, schema_matched

def main():
    print("Starting Dataset Audit Phase 1 (Schema Normalization Corrected)...")
    
    base_dir = Path(__file__).parent
    files_to_audit = [
        "alpaca_qa_1000.json",
        "dolly_conversation_500.json",
        "stories_500.json",
        "merged_instruction.json"
    ]
    
    tokenizer_path = base_dir.parent / "tokenizer" / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    
    all_samples = []
    
    for filename in files_to_audit:
        filepath = base_dir / filename
        if filepath.exists():
            with open(filepath, 'r', encoding='utf-8') as f:
                try:
                    data = json.load(f)
                    for item in data:
                        item['_source_file'] = filename
                    all_samples.extend(data)
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
                    
    total_raw = len(all_samples)
    print(f"Loaded {total_raw} total samples across files.")
    
    schema_counts = Counter()
    
    unique_hashes = set()
    clean_samples = []
    
    duplicate_count = 0
    missing_instruction = 0
    missing_output = 0
    empty_samples = 0
    invalid_records = 0
    
    for item in all_samples:
        if not isinstance(item, dict):
            invalid_records += 1
            continue
            
        norm, schema = normalize_sample(item, item.get("_source_file"))
        schema_counts[schema] += 1
        
        instruction = str(norm["instruction"]).strip()
        input_text = str(norm["input"]).strip()
        output_text = str(norm["output"]).strip()
        
        if not instruction and not input_text and not output_text:
            empty_samples += 1
            continue
            
        if not instruction and not input_text:
            missing_instruction += 1
            continue
            
        if not output_text:
            missing_output += 1
            continue
            
        # Deduplication
        content_hash = hash(instruction + input_text + output_text)
        if content_hash in unique_hashes:
            duplicate_count += 1
            continue
            
        unique_hashes.add(content_hash)
        
        clean_samples.append({
            "instruction": instruction,
            "input": input_text,
            "output": output_text
        })
        
    # Schema Report Generation
    schema_report = f"""# Dataset Schema Normalization Report

## 1. Normalization Summary
The original dataset contained multiple conflicting JSON schemas which resulted in false missing values.

### Detected Schemas:
"""
    for schema, count in schema_counts.most_common():
        schema_report += f"- **{schema}**: {count} samples\n"
        
    schema_report += f"""
### Normalization Results:
- **Total Valid Samples Recovered:** {len(clean_samples)} (After duplicates removed)
- **Duplicate Samples Detected:** {duplicate_count}
- **Missing Instructions Remaining:** {missing_instruction}
- **Missing Outputs Remaining:** {missing_output}
- **Empty Samples:** {empty_samples}
- **Invalid JSON Records:** {invalid_records}
"""
    with open(base_dir / "dataset_schema_report.md", "w", encoding="utf-8") as f:
        f.write(schema_report)
        
    # 2. Token Length Analysis & Categorization
    categories = Counter()
    
    prompt_lengths = []
    response_lengths = []
    total_lengths = []
    
    extremely_short = 0
    extremely_long = 0
    
    longest_sample = {"len": 0, "text": ""}
    shortest_sample = {"len": float('inf'), "text": ""}
    
    for item in clean_samples:
        instruction = item["instruction"]
        input_text = item["input"]
        output_text = item["output"]
        
        # Categorize
        cat = classify_category(instruction, input_text)
        categories[cat] += 1
        
        # Tokenize
        prompt_text = f"User: {instruction}\\nContext: {input_text}\\nAssistant: " if input_text else f"User: {instruction}\\nAssistant: "
        
        prompt_toks = len(tokenizer.encode(prompt_text).ids)
        response_toks = len(tokenizer.encode(output_text).ids)
        total_toks = prompt_toks + response_toks
        
        prompt_lengths.append(prompt_toks)
        response_lengths.append(response_toks)
        total_lengths.append(total_toks)
        
        if total_toks < 10:
            extremely_short += 1
        if total_toks > 1024:
            extremely_long += 1
            
        if total_toks > longest_sample["len"]:
            longest_sample = {"len": total_toks, "text": prompt_text + output_text}
        if total_toks < shortest_sample["len"]:
            shortest_sample = {"len": total_toks, "text": prompt_text + output_text}
            
    # Calculate statistics
    avg_prompt = np.mean(prompt_lengths) if prompt_lengths else 0
    avg_response = np.mean(response_lengths) if response_lengths else 0
    avg_total = np.mean(total_lengths) if total_lengths else 0
    p95_total = np.percentile(total_lengths, 95) if total_lengths else 0
    
    recommended_max_length = int(min(1024, max(512, 2 ** np.ceil(np.log2(max(1, p95_total))))))
    
    # 3. Validation Split Generation
    random.seed(42)
    random.shuffle(clean_samples)
    
    split_idx = int(len(clean_samples) * 0.9)
    train_data = clean_samples[:split_idx]
    val_data = clean_samples[split_idx:]
    
    with open(base_dir / "train_instruction.json", "w", encoding="utf-8") as f:
        json.dump(train_data, f, indent=4)
        
    with open(base_dir / "val_instruction.json", "w", encoding="utf-8") as f:
        json.dump(val_data, f, indent=4)
        
    # 4. Generate Markdown Report
    report = f"""# RadiverseGPT V2 - Phase 1 Dataset Audit Report

## 1. Dataset Summary
- **Total Raw Samples Loaded:** {total_raw}
- **Cleaned Unique Samples:** {len(clean_samples)}

## 2. Train/Validation Split
- **Training Set:** {len(train_data)} samples (90%) -> `train_instruction.json`
- **Validation Set:** {len(val_data)} samples (10%) -> `val_instruction.json`
- *Deterministic random seed (42) applied for reproducibility.*

## 3. Quality Issues Detected
- **Exact Duplicates Removed:** {duplicate_count}
- **Missing Instructions:** {missing_instruction}
- **Missing Outputs:** {missing_output}
- **Empty Samples:** {empty_samples}
- **Invalid JSON Records:** {invalid_records}
- **Extremely Short (<10 tokens):** {extremely_short}
- **Extremely Long (>1024 tokens):** {extremely_long}

## 4. Category Distribution
| Category | Count | Percentage |
|----------|-------|------------|
"""
    for cat, count in categories.most_common():
        pct = (count / len(clean_samples)) * 100
        report += f"| {cat} | {count} | {pct:.1f}% |\n"
        
    report += f"""
## 5. Token Length Statistics (Tokenizer Accurate)
- **Average Prompt Length:** {avg_prompt:.1f} tokens
- **Average Response Length:** {avg_response:.1f} tokens
- **Average Total Sequence:** {avg_total:.1f} tokens
- **95th Percentile Sequence Length:** {p95_total:.1f} tokens

### Extremes
- **Shortest Sample:** {shortest_sample['len']} tokens
  > "{shortest_sample['text'][:100]}..."
- **Longest Sample:** {longest_sample['len']} tokens
  > "{longest_sample['text'][:100]}..."

## 6. Recommended Fine-Tuning Settings
Based on the dataset distribution and your RTX 4050 (6GB VRAM) constraints, the following parameters are strongly recommended for Phase 3:

- **Recommended MAX_LENGTH:** `{recommended_max_length}` (Covers >95% of samples without extreme padding waste).
- **Recommended Batch Size:** `2` (With Gradient Accumulation Steps = `8` to achieve an effective batch size of 16).
- **Recommended Learning Rate:** `5e-5` (Optimal for instruction tuning to avoid catastrophic forgetting).
- **Gradient Checkpointing:** `DISABLED` (Dataset is small enough and context length is well within VRAM limits).
"""

    with open(base_dir / "dataset_audit_report.md", "w", encoding="utf-8") as f:
        f.write(report)
        
    print("Audit Complete! Schema Report and Audit Report saved.")

if __name__ == "__main__":
    main()
