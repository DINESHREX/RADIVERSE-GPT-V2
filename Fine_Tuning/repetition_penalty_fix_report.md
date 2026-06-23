# Repetition Penalty Fix Report

## Old Logic
```python
if repetition_penalty != 1.0:
    for token in set(input_tensor[0].tolist()):
        if logits[0, token] > 0: logits[0, token] /= repetition_penalty
        else: logits[0, token] *= repetition_penalty
```

## New Logic
```python
if repetition_penalty != 1.0:
    special_tokens = {self.user_token_id, self.assistant_token_id, self.end_token_id}
    for token in set(input_tensor[0].tolist()):
        if not use_old_settings and token in special_tokens:
            continue
        if logits[0, token] > 0: logits[0, token] /= repetition_penalty
        else: logits[0, token] *= repetition_penalty
```

## Expected Impact
By excluding special tokens from the penalty list, the model is no longer artificially blocked from predicting the `<|end|>` token when it is time to stop generating. This prevents runaway generation and structure degradation.
