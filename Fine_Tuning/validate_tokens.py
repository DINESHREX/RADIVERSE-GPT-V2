import sys
import json
from pathlib import Path
from tokenizers import Tokenizer

def main():
    base_dir = Path("e:/radiverse_gpt_v2")
    tokenizer_path = base_dir / "tokenizer" / "tokenizer.json"
    report_path = base_dir / "Fine_Tuning" / "special_token_validation_report.md"
    
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    
    test_string = "<|user|>\nHello\n\n<|assistant|>\nHi\n<|end|>"
    
    encoded = tokenizer.encode(test_string)
    token_ids = encoded.ids
    token_pieces = encoded.tokens
    
    # Check if they are single tokens
    user_token_str = "<|user|>"
    assistant_token_str = "<|assistant|>"
    end_token_str = "<|end|>"
    
    user_is_dedicated = user_token_str in token_pieces
    assistant_is_dedicated = assistant_token_str in token_pieces
    end_is_dedicated = end_token_str in token_pieces
    
    report = f"""# Special Token Validation Report

## 1. Test Input
```text
{test_string}
```

## 2. Tokenizer Output

### Token IDs
`{token_ids}`

### Decoded Token Pieces
`{token_pieces}`

## 3. Verification Results

| Special String | Treated as Dedicated Token? | Subword Splits |
|----------------|-----------------------------|----------------|
| `<|user|>` | {user_is_dedicated} | {[t for t in token_pieces if t in user_token_str or t in '<|user|>']} |
| `<|assistant|>` | {assistant_is_dedicated} | {[t for t in token_pieces if t in assistant_token_str or t in '<|assistant|>']} |
| `<|end|>` | {end_is_dedicated} | {[t for t in token_pieces if t in end_token_str or t in '<|end|>']} |

## 4. Conclusion
The special tokens are **{"NOT " if not (user_is_dedicated and assistant_is_dedicated and end_is_dedicated) else ""}**treated as dedicated single tokens. 

Because they are split into multiple subword pieces, the model will see them as a sequence of punctuation and text rather than atomic control signals. While models *can* learn multi-token patterns, professional instruction-tuning typically involves expanding the tokenizer vocabulary and resizing the embedding layer to treat these as dedicated `[SPECIAL]` tokens.
"""

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
        
    print("Special token validation complete. Report generated.")

if __name__ == "__main__":
    main()
