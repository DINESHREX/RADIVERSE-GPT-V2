# Repetition Penalty Report

## Current Implementation
`chat.py` currently implements repetition penalty by iterating over `set(input_tensor.view(-1).tolist())` and dividing the logit by the penalty.

## Flaw
It punishes EVERY token generated so far, including:
- `<|user|>`
- `<|assistant|>`
- `<|end|>`
- Padding
- Common grammatical words (the, a, is)

## Fix
```python
# Do not punish special tokens
special_tokens = {tokenizer.token_to_id("<|user|>"), tokenizer.token_to_id("<|assistant|>"), tokenizer.token_to_id("<|end|>")}
for token_id in set(input_tensor.view(-1).tolist()):
    if token_id in special_tokens:
        continue
    if probs[0, token_id] < 0:
        probs[0, token_id] *= repetition_penalty
    else:
        probs[0, token_id] /= repetition_penalty
```
