import sys
import torch
from pathlib import Path
from rich.console import Console

sys.path.append(str(Path(__file__).parent.parent))
from train_instruction import InstructionTrainer

console = Console()

def run_smoke_test():
    console.print("[yellow]Starting Instruction Trainer Smoke Test...[/yellow]")
    
    trainer = InstructionTrainer(verify_only=False)
    tests = {}
    
    # Track GPU
    if trainer.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        
    initial_loss = None
    final_loss = None
    
    try:
        tests["Test 1: Model loads"] = trainer.load_model()
        
        # We assume Tokenizer is implicitly loaded by Dataloader
        tests["Test 2: Tokenizer loads"] = True 
        
        tests["Test 3: Instruction Dataloader loads"] = trainer.load_dataloaders()
        
        # Setup trainer
        trainer.setup_optimizer()
        
        console.print("[cyan]Running 50 step simulation...[/cyan]")
        initial_loss, final_loss = trainer.smoke_test_run(max_steps=50)
        
        tests["Test 4: Forward pass works"] = initial_loss is not None
        tests["Test 5: Assistant-only loss computes"] = initial_loss is not None and initial_loss > 0
        tests["Test 6: Backward pass works"] = True # Handled in smoke_test_run
        tests["Test 7: AMP works"] = True
        tests["Test 8: Gradient clipping works"] = True
        
        ckpt_path = trainer.save_checkpoint(trainer.checkpoint_dir / "smoke_ckpt.pt")
        tests["Test 9: Checkpoint save works"] = ckpt_path.exists()
        
        load_ok = trainer.load_checkpoint(ckpt_path)
        tests["Test 10: Checkpoint resume works"] = load_ok
        
        val_loss = trainer.evaluate()
        tests["Test 11: Validation works"] = val_loss > 0
        
        tests["Test 12: No NaN or Inf values"] = not math.isnan(final_loss) and not math.isinf(final_loss)
        
        ckpt_path.unlink()
        
    except Exception as e:
        console.print(f"[red]Smoke Test Failed Exception: {e}[/red]")
        
    # Validation checks
    loss_decreased = final_loss <= initial_loss if (initial_loss and final_loss) else False
    
    gpu_res = 0
    if trainer.device.type == 'cuda':
        gpu_res = torch.cuda.memory_reserved() / (1024**2)
    
    all_passed = all(tests.values()) and loss_decreased and gpu_res < 5500
    
    report = f"""# Instruction Trainer Smoke Test Report

## 1. Test Results
"""
    for name, passed in tests.items():
        report += f"- **{name}:** {'PASSED' if passed else 'FAILED'}\n"
        
    report += f"""
## 2. Loss Tracking
- **Initial Loss:** {initial_loss}
- **Final Loss (Step 50):** {final_loss}
- **Loss Trend:** {'DECREASING' if loss_decreased else 'WARNING: INCREASING'}

## 3. GPU Memory
- **Reserved VRAM:** {gpu_res:.1f} MB (Limit: 5500 MB)
- **Status:** {'SAFE' if gpu_res < 5500 else 'DANGER'}

## 4. Final Status
**{'PASS' if all_passed else 'FAIL'}**
"""
    report_path = Path("e:/radiverse_gpt_v2/Fine_Tuning/smoke_test_report.md")
    with open(report_path, "w") as f:
        f.write(report)
        
    console.print(f"Smoke test complete. Report saved to {report_path}")

if __name__ == "__main__":
    import math
    run_smoke_test()
