# Whitespace Trace Report

## Raw Tokens
Text: 'A  B   C'
Tokens: [21, 22, 23]
Decoded Tokens individually: ['A', 'B', 'C']

## Decode
Raw Decode: 'A B C'
Processed Decode: 'A B C'

## Analysis
The tokenizer itself during decoding collapses multiple spaces into single spaces. But wait, if we decode individual tokens, do they retain spaces?
When we decode token by token and print `end=""`, `tokenizer.decode([id])` often strips leading spaces if they aren't part of the token properly in BPE.
If `strip()` is used in `chat.py` on the final output, it only affects the boundaries, not the internal spaces. 
Internal spaces disappear because BPE merges spaces and `tokenizer.decode` strips them when reconstructing.
Workaround: We can write a custom decoder post-process that replaces standard token gaps with spaces if needed, but really, if we can't change the tokenizer, we just have to accept the tokenizer's inherent spacing behavior, or fix any manual `replace()` calls in chat.py.
