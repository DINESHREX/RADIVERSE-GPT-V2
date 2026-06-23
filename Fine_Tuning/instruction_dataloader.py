import sys
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader

# Ensure we can import tokenizer and config
sys.path.append(str(Path(__file__).parent.parent))
from tokenizers import Tokenizer

# ==========================================
# CHAT TOKENS
# ==========================================
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
END_TOKEN = "<|end|>"

# ==========================================
# NORMALIZATION LAYER
# ==========================================
def normalize_sample(raw_sample):
    norm = {"instruction": "", "input": "", "output": ""}
    if "user" in raw_sample and "assistant" in raw_sample:
        norm["instruction"] = str(raw_sample["user"])
        norm["output"] = str(raw_sample["assistant"])
    elif "instruction" in raw_sample and "context" in raw_sample and "response" in raw_sample:
        norm["instruction"] = str(raw_sample["instruction"])
        norm["input"] = str(raw_sample["context"])
        norm["output"] = str(raw_sample["response"])
    elif "instruction" in raw_sample and "response" in raw_sample and "context" not in raw_sample:
        norm["instruction"] = str(raw_sample["instruction"])
        norm["output"] = str(raw_sample["response"])
    elif "instruction" in raw_sample and "output" in raw_sample:
        norm["instruction"] = str(raw_sample["instruction"])
        norm["input"] = str(raw_sample.get("input", ""))
        norm["output"] = str(raw_sample["output"])
    return norm

# ==========================================
# CHAT TEMPLATE BUILDER
# ==========================================
def build_chat_template(instruction, input_text, output_text):
    instruction = instruction.strip()
    input_text = input_text.strip()
    output_text = output_text.strip()
    if input_text:
        template = f"{USER_TOKEN}\n{instruction}\n\nContext:\n{input_text}\n\n{ASSISTANT_TOKEN}\n{output_text}\n{END_TOKEN}"
    else:
        template = f"{USER_TOKEN}\n{instruction}\n\n{ASSISTANT_TOKEN}\n{output_text}\n{END_TOKEN}"
    return template

# ==========================================
# DATASET AND VALIDATION
# ==========================================
class InstructionDataset(Dataset):
    def __init__(self, json_path, tokenizer_path, max_length=512, debug_mode=False):
        with open(json_path, 'r', encoding='utf-8') as f:
            self.raw_data = json.load(f)
            
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.max_length = max_length
        self.debug_mode = debug_mode
        self.valid_data = []
        
        self.assistant_token_id = self.tokenizer.token_to_id(ASSISTANT_TOKEN)
        if self.assistant_token_id is None:
            raise ValueError(f"CRITICAL ERROR: {ASSISTANT_TOKEN} not found in tokenizer vocabulary!")
            
        for idx, raw_sample in enumerate(self.raw_data):
            norm_sample = normalize_sample(raw_sample)
            if not norm_sample["instruction"] and not norm_sample["output"]:
                continue
                
            chat_str = build_chat_template(norm_sample["instruction"], norm_sample["input"], norm_sample["output"])
            self._validate_template(chat_str, idx)
            
            tokens = self.tokenizer.encode(chat_str).ids
            if not tokens:
                raise ValueError(f"Tokenization failed for sample {idx}: Empty token sequence.")
                
            self.valid_data.append({
                "chat_str": chat_str,
                "tokens": tokens,
                "raw_sample": raw_sample
            })
            
    def _validate_template(self, chat_str, idx):
        if USER_TOKEN not in chat_str: raise ValueError(f"Sample {idx}: Missing USER_TOKEN")
        if ASSISTANT_TOKEN not in chat_str: raise ValueError(f"Sample {idx}: Missing ASSISTANT_TOKEN")
        if END_TOKEN not in chat_str: raise ValueError(f"Sample {idx}: Missing END_TOKEN")

    def __len__(self):
        return len(self.valid_data)

    def __getitem__(self, idx):
        item = self.valid_data[idx]
        tokens = item["tokens"]
        
        # Truncate
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
            
        # Initialize arrays
        input_ids = []
        labels = []
        loss_mask = []
        attention_mask = []
        
        # Find assistant token index
        try:
            assistant_idx = tokens.index(self.assistant_token_id)
        except ValueError:
            # If the assistant token is missing, it means the user prompt exceeded max_length.
            # We mask the entire sequence.
            assistant_idx = len(tokens)
            
        # Build sequence
        # We need input_ids to be length N
        # labels to be length N, where labels[i] is the target for input_ids[i]
        seq_len = len(tokens)
        
        for i in range(seq_len):
            input_ids.append(tokens[i])
            attention_mask.append(1)
            
            # The label for token i is token i+1.
            # If we are at the end, there is no next token.
            if i + 1 < seq_len:
                next_token = tokens[i+1]
                
                # Masking logic
                if i < assistant_idx:
                    # User prompt section -> IGNORE
                    labels.append(-100)
                    loss_mask.append(0)
                else:
                    # Assistant section -> TRAIN
                    labels.append(next_token)
                    loss_mask.append(1)
            else:
                # Last token has no target
                labels.append(-100)
                loss_mask.append(0)
                
        # Pad up to max_length
        pad_len = self.max_length - len(input_ids)
        if pad_len > 0:
            input_ids.extend([0] * pad_len)
            attention_mask.extend([0] * pad_len)
            labels.extend([-100] * pad_len)
            loss_mask.extend([0] * pad_len)
            
        if self.debug_mode and idx < 3:
            print("---")
            print("## ORIGINAL SAMPLE")
            print(json.dumps(item["raw_sample"], indent=2))
            print("---")
            print("## CHAT TEMPLATE")
            print(item["chat_str"])
            print("---")
            print("## INPUT IDS")
            print(input_ids[:seq_len+2]) # show a bit of padding
            print("---")
            print("## DECODED TOKENS")
            print(self.tokenizer.decode(input_ids[:seq_len], skip_special_tokens=False))
            print("---")
            print("## LABELS")
            print(labels[:seq_len+2])
            print("---")
            print("## LOSS MASK")
            print(loss_mask[:seq_len+2])
            print("---")
            print("## ATTENTION MASK")
            print(attention_mask[:seq_len+2])
            print("---\n")
            
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
            torch.tensor(attention_mask, dtype=torch.long),
            torch.tensor(loss_mask, dtype=torch.long)
        )

def get_instruction_dataloader(json_path, tokenizer_path, batch_size, max_length, debug=False):
    dataset = InstructionDataset(json_path, tokenizer_path, max_length, debug_mode=debug)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)