# FINAL FIX PLAN (Quality Improvement)

## Executive Summary
This plan details the fixes to inference and generation required to improve model quality without modifying the existing tokenizer or retraining the model immediately.

## Issue Rankings

### 1. Repetition Penalty Breaking Special Tokens
- **Severity**: Critical
- **Evidence**: `chat.py` penalizes `<|end|>` and `<|user|>` tokens if they appeared in history, causing infinite generation loops or prompt bleed.
- **Fix**: Exclude special tokens from `repetition_penalty` loop in `chat.py`.
- **Expected Improvement**: Fixes runaway generation and structural breakdown.

### 2. Spacing Loss in Decode Pipeline
- **Severity**: High
- **Evidence**: `tokenizer.decode()` automatically collapses/strips spaces. 
- **Fix**: In `chat.py`, use a custom whitespace reconstruction or rely on standard HuggingFace `skip_special_tokens=True` while injecting an explicit space before streaming decoded tokens if the raw token started with a space.
- **Expected Improvement**: Fixes squashed words without modifying `tokenizer.json`.

### 3. Suboptimal Generation Parameters
- **Severity**: Medium
- **Evidence**: Previous settings used `repetition_penalty=1.15` and unbounded `top_k`, leading to grammar degradation.
- **Fix**: Use `generation_config.py` with Temp=0.7, Top-K=40, Top-P=0.9, Penalty=1.10.
- **Expected Improvement**: Smoother, more grammatically correct responses.

### 4. QA Dataset Deficiency
- **Severity**: Critical (For Phase 2 Instruction Tuning)
- **Evidence**: Only ~670 QA samples vs ~474 massive story samples.
- **Fix**: Expand QA dataset to 5,000+ samples.
- **Expected Improvement**: Vastly improved factual recall and instruction following.

## Recommended Fix Order
1. Implement `generation_config.py`.
2. Update `chat.py` repetition penalty logic.
3. Review and approve `qa_dataset_expansion_plan.md`.
