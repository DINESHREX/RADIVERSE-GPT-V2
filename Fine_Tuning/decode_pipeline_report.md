# Decode Pipeline Trace Report

## Raw Output
Prompt: `Who are you?`
Raw Token IDs Generated: [1013, 92, 47, 696, 582, 138, 243, 328, 309, 138, 169, 7, 77, 309, 138, 169, 78, 328, 9]
Raw `tokenizer.decode(ids)`: 'There is a place where you can get what you want , and what you want to get .'
Processed `decode(ids, skip_special_tokens=True).strip()`: 'There is a place where you can get what you want , and what you want to get .'
Final Terminal Output: 'There is a place where you can get what you want , and what you want to get .'

## Finding
The underlying SentencePiece/BPE tokenizer inherently merges multiple spaces into single spaces during decode. Strip handles leading/trailing, but mid-string space compression is hardcoded in the tokenizer's byte fallback logic. We preserve spacing by passing clean strings, but complex tabs/spaces are inevitably collapsed.
