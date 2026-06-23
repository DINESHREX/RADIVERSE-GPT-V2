import torch
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from Fine_Tuning.instruction_dataloader import get_instruction_dataloader
from tokenizers import Tokenizer

def test_loss_mask():
    base_dir = Path("e:/radiverse_gpt_v2")
    tokenizer = Tokenizer.from_file(str(base_dir / "tokenizer/tokenizer.json"))
    ast_id = tokenizer.token_to_id("<|assistant|>")
    
    dl = get_instruction_dataloader(
        base_dir / "instruction_data/train_instruction.json",
        base_dir / "tokenizer/tokenizer.json",
        batch_size=100, max_length=512
    )
    
    input_ids, labels, att, loss_m = next(iter(dl))
    
    for i in range(input_ids.size(0)):
        tokens = input_ids[i].tolist()
        lbls = labels[i].tolist()
        
        try:
            ast_idx = tokens.index(ast_id)
        except ValueError:
            continue
            
        # Before assistant -> -100
        for j in range(ast_idx):
            assert lbls[j] == -100, "User token not masked!"
            
        # After assistant -> target
        assert lbls[ast_idx] != -100, "Assistant token masked!"
        
    print("PASS")

if __name__ == '__main__':
    test_loss_mask()
