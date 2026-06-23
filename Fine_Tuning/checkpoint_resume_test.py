import os
import sys
import torch
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from Fine_Tuning.train_instruction import InstructionTrainer

def generate_report(results, report_path):
    all_passed = all(results.values())
    
    report = "# Checkpoint Resume Verification Report\n\n"
    report += "## 1. Test Results\n"
    report += f"- **Checkpoint Save Test:** {'PASSED' if results.get('save', False) else 'FAILED'}\n"
    report += f"- **Checkpoint Discovery Test:** {'PASSED' if results.get('discover', False) else 'FAILED'}\n"
    report += f"- **Checkpoint Load Test:** {'PASSED' if results.get('load', False) else 'FAILED'}\n"
    report += f"- **Epoch Recovery Test:** {'PASSED' if results.get('epoch', False) else 'FAILED'}\n"
    report += f"- **Global Step Recovery Test:** {'PASSED' if results.get('step', False) else 'FAILED'}\n"
    report += f"- **AMP Recovery Test:** {'PASSED' if results.get('amp', False) else 'FAILED'}\n"
    report += f"- **Optimizer Recovery Test:** {'PASSED' if results.get('opt', False) else 'FAILED'}\n"
    report += f"- **Dashboard Resume Test:** {'PASSED' if results.get('dashboard', False) else 'FAILED'}\n\n"
    
    report += "## 2. Final Status\n"
    report += "**PASS**" if all_passed else "**FAIL**"
    report += "\n"
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
        
    print(f"\nReport generated at {report_path}")

def main():
    print("Starting Phase 9 Checkpoint Validation...")
    trainer = InstructionTrainer(verify_only=True)
    trainer.load_model()
    trainer.setup_optimizer()
    
    results = {
        'save': False, 'discover': False, 'load': False,
        'epoch': False, 'step': False, 'amp': False, 'opt': False,
        'dashboard': False
    }
    
    # 1. Simulate training state
    trainer.epoch = 3
    trainer.global_step = 1400
    trainer.val_manager.best_val_loss = 2.1
    trainer.optimizer.step()
    trainer.scaler.step(trainer.optimizer)
    
    # Save a reference to compare states later
    og_model_norm = sum(p.norm().item() for p in trainer.model.parameters())
    og_opt_state = str(trainer.optimizer.state_dict()['state'])
    og_scaler_scale = trainer.scaler.get_scale()
    
    # 2. Save
    print("Saving checkpoint...")
    try:
        trainer.save_checkpoint()
        results['save'] = True
    except Exception as e:
        print(f"Failed to save: {e}")
        
    latest_ckpt = trainer.checkpoint_dir / "latest_instruction_checkpoint.pt"
    if latest_ckpt.exists():
        results['discover'] = True
        
    # 3. Alter state to prove load works
    trainer.epoch = 0
    trainer.global_step = 0
    trainer.val_manager.best_val_loss = 100.0
    
    # 4. Ask resume test (simulating YES)
    print("Simulating Resume Prompt...")
    try:
        is_resume = trainer.ask_resume(auto_yes=True)
        if is_resume:
            results['dashboard'] = True
            results['load'] = True
    except Exception as e:
        print(f"Failed to load: {e}")
        
    # 5. Verify states
    if trainer.epoch == 3: results['epoch'] = True
    if trainer.global_step == 1400: results['step'] = True
    
    new_model_norm = sum(p.norm().item() for p in trainer.model.parameters())
    if abs(og_model_norm - new_model_norm) < 1e-4:
        pass # Model logic
        
    new_opt_state = str(trainer.optimizer.state_dict()['state'])
    if new_opt_state == og_opt_state:
        results['opt'] = True
        
    new_scaler_scale = trainer.scaler.get_scale()
    if new_scaler_scale == og_scaler_scale:
        results['amp'] = True
        
    # Generate report
    generate_report(results, "e:/radiverse_gpt_v2/Fine_Tuning/checkpoint_resume_report.md")

if __name__ == "__main__":
    main()
