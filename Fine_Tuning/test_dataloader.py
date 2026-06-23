import sys
import json
import random
import torch
import numpy as np
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text

from instruction_dataloader import InstructionDataset, get_instruction_dataloader, USER_TOKEN, ASSISTANT_TOKEN, END_TOKEN

sys.path.append(str(Path(__file__).parent.parent))
from tokenizers import Tokenizer

console = Console()

def main():
    base_dir = Path("e:/radiverse_gpt_v2")
    tokenizer_path = base_dir / "tokenizer" / "tokenizer.json"
    json_path = base_dir / "instruction_data" / "train_instruction.json"
    report_path = base_dir / "Fine_Tuning" / "dataloader_validation_report.md"
    
    # ----------------------------------------------------
    # LOAD DATASET
    # ----------------------------------------------------
    dataset = InstructionDataset(
        json_path=json_path,
        tokenizer_path=tokenizer_path,
        max_length=512,
        debug_mode=False
    )
    tokenizer = dataset.tokenizer
    assistant_id = tokenizer.token_to_id(ASSISTANT_TOKEN)
    
    # Randomly select 10 indices
    random.seed(42)
    sample_indices = random.sample(range(len(dataset)), min(10, len(dataset)))
    
    # Metrics
    seq_lens = []
    trainable_counts = []
    ignored_counts = []
    pad_counts = []
    
    tests_passed = {
        "Shape Correctness": True,
        "Loss Masking Correctness": True,
        "Assistant Region Correctness": True,
        "Padding Correctness": True,
        "Loss Mask Consistency": True,
        "Sequence Integrity": True,
        "Batch Validation": True
    }
    
    # ----------------------------------------------------
    # DASHBOARD HEADER
    # ----------------------------------------------------
    header = Panel(
        "[bold cyan]RADIVERSE GPT V2[/bold cyan]\n[bold white]INSTRUCTION DATALOADER VALIDATION[/bold white]",
        border_style="blue",
        expand=False
    )
    console.print(header)
    
    # ----------------------------------------------------
    # RUN VALIDATION ON 10 SAMPLES
    # ----------------------------------------------------
    for i, idx in enumerate(sample_indices):
        input_ids, labels, attention_mask, loss_mask = dataset[idx]
        
        in_ids = input_ids.tolist()
        lbls = labels.tolist()
        att_mask = attention_mask.tolist()
        l_mask = loss_mask.tolist()
        
        # Test 1: Shape Correctness
        if not (len(in_ids) == len(lbls) == len(att_mask) == len(l_mask) == 512):
            tests_passed["Shape Correctness"] = False
            
        try:
            pad_start = att_mask.index(0)
        except ValueError:
            pad_start = 512
            
        seq_len = pad_start
        padding_count = 512 - seq_len
        
        # Test 6: Sequence Integrity
        if assistant_id not in in_ids:
            tests_passed["Sequence Integrity"] = False
            continue
            
        assistant_idx = in_ids.index(assistant_id)
        
        # Calculate Tokens
        ignored = assistant_idx
        trainable = seq_len - ignored
        
        seq_lens.append(seq_len)
        trainable_counts.append(trainable)
        ignored_counts.append(ignored)
        pad_counts.append(padding_count)
        
        # Test 2: Loss Masking Correctness
        if not all(l == -100 for l in lbls[:assistant_idx]):
            tests_passed["Loss Masking Correctness"] = False
            
        # Test 3: Assistant Region Correctness
        if not all(l != -100 for l in lbls[assistant_idx:seq_len-1]):
            tests_passed["Assistant Region Correctness"] = False
            
        # Test 4: Padding Correctness
        if padding_count > 0:
            if not all(a == 0 for a in att_mask[seq_len:]) or not all(l == -100 for l in lbls[seq_len:]):
                tests_passed["Padding Correctness"] = False
                
        # Test 5: Loss Mask Consistency
        if not all((l_mask[k] == 1) == (lbls[k] != -100) for k in range(512)):
            tests_passed["Loss Mask Consistency"] = False
            
        # ----------------------------------------------------
        # VISUALIZATION FOR FIRST SAMPLE
        # ----------------------------------------------------
        if i == 0:
            console.print("\n[bold yellow]=== SAMPLE 1 DETAILED VISUALIZATION ===[/bold yellow]")
            
            # Metrics Table
            metrics_table = Table(show_header=False, box=None)
            metrics_table.add_column("Metric", style="cyan")
            metrics_table.add_column("Value", style="magenta")
            metrics_table.add_row("Dataset Sample Index", str(idx))
            metrics_table.add_row("Sequence Length", str(seq_len))
            metrics_table.add_row("Assistant Token ID", str(assistant_id))
            metrics_table.add_row("Assistant Start Position", str(assistant_idx))
            metrics_table.add_row("Total Tokens", "512")
            metrics_table.add_row("Trainable Tokens", str(trainable))
            metrics_table.add_row("Ignored Tokens", str(ignored))
            metrics_table.add_row("Padding Tokens", str(padding_count))
            metrics_table.add_row("Loss Mask Coverage %", f"{(trainable/512)*100:.1f}%")
            
            console.print(Panel(metrics_table, title="[bold]Metrics[/bold]", expand=False))
            
            # Token Visualization
            console.print("\n[bold]TOKEN VISUALIZATION[/bold]")
            vis_text = Text()
            for k in range(min(seq_len + 5, 512)):
                tok_str = tokenizer.decode([in_ids[k]], skip_special_tokens=False)
                if not tok_str.strip(): tok_str = "[WS]"
                
                if k < assistant_idx:
                    vis_text.append(tok_str + " ", style="red")
                elif k < seq_len:
                    vis_text.append(tok_str + " ", style="green")
                else:
                    vis_text.append("[PAD] ", style="bright_black")
            console.print(vis_text)
            
            # Mask Visualization
            console.print("\n[bold]MASK VISUALIZATION (Truncated)[/bold]")
            mask_table = Table(box=None)
            mask_table.add_column("Token Index", style="cyan")
            mask_table.add_column("Token", style="white")
            mask_table.add_column("Train/Ignore Status", style="magenta")
            
            # Show boundaries
            display_indices = list(range(max(0, assistant_idx - 3), min(seq_len, assistant_idx + 4)))
            for k in display_indices:
                tok_str = tokenizer.decode([in_ids[k]], skip_special_tokens=False)
                status = "TRAIN" if l_mask[k] == 1 else "IGNORE"
                color = "green" if status == "TRAIN" else "red"
                mask_table.add_row(str(k), tok_str.strip() or "[WS]", f"[{color}]{status}[/{color}]")
                
            console.print(mask_table)
            
    # ----------------------------------------------------
    # RUN BATCH VALIDATION
    # ----------------------------------------------------
    dl = get_instruction_dataloader(json_path, tokenizer_path, batch_size=4, max_length=512, debug=False)
    batch = next(iter(dl))
    b_input_ids, b_labels, b_att_mask, b_loss_mask = batch
    
    if b_input_ids.shape != (4, 512) or b_labels.shape != (4, 512) or b_att_mask.shape != (4, 512) or b_loss_mask.shape != (4, 512):
        tests_passed["Batch Validation"] = False
        
    # ----------------------------------------------------
    # GENERATE MARKDOWN REPORT
    # ----------------------------------------------------
    all_passed = all(tests_passed.values())
    
    report = f"""# Dataloader Validation Report

## 1. Stress Test Results (10 Random Samples)
- **Average Sequence Length:** {np.mean(seq_lens):.1f} tokens
- **Average Trainable Tokens:** {np.mean(trainable_counts):.1f} tokens
- **Average Ignored Tokens:** {np.mean(ignored_counts):.1f} tokens
- **Average Padding Tokens:** {np.mean(pad_counts):.1f} tokens

## 2. Validation Tests
"""
    for test_name, passed in tests_passed.items():
        status = "PASSED" if passed else "FAILED"
        report += f"- **{test_name}:** {status}\n"
        
    report += f"""
## 3. Final Status
**{"PASS" if all_passed else "FAIL"}**
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
        
    # Dashboard summary
    console.print("\n[bold yellow]=== VALIDATION SUMMARY ===[/bold yellow]")
    for test_name, passed in tests_passed.items():
        color = "green" if passed else "red"
        console.print(f"{test_name}: [{color}]{'PASS' if passed else 'FAIL'}[/{color}]")
        
    final_color = "bold green" if all_passed else "bold red"
    console.print(f"\nFinal Status: [{final_color}]{'PASS' if all_passed else 'FAIL'}[/{final_color}]")
    console.print(f"Report saved to: {report_path}")

if __name__ == "__main__":
    main()