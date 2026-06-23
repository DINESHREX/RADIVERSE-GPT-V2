import os
from pathlib import Path

def verify_report():
    report_path = Path("e:/radiverse_gpt_v2/Fine_Tuning/final_instruction_tuning_report.md")
    if not report_path.exists():
        print("FAIL: Report does not exist.")
        return False
        
    text = report_path.read_text(encoding="utf-8")
    
    required_sections = [
        "SECTION 1 — DATASET STATISTICS",
        "SECTION 2 — TRAINING CONFIGURATION",
        "SECTION 3 — TRAINING RESULTS",
        "SECTION 4 — CHECKPOINT INFORMATION",
        "SECTION 5 — INSTRUCTION FOLLOWING EVALUATION",
        "SECTION 6 — QUALITY ASSESSMENT",
        "SECTION 7 — PERFORMANCE METRICS",
        "SECTION 8 — IMPROVEMENTS ACHIEVED",
        "SECTION 9 — FINAL RECOMMENDATIONS",
        "SECTION 10 — FINAL VERDICT"
    ]
    
    for section in required_sections:
        if section not in text:
            print(f"FAIL: Missing section: {section}")
            return False
            
    # Verify Checkpoint Paths
    if "checkpoints/best_model.pt" not in text:
        print("FAIL: Missing best_model.pt reference")
        return False
    if "best_instruction_model.pt" not in text:
        print("FAIL: Missing best_instruction_model.pt reference")
        return False
    if "latest_instruction_checkpoint.pt" not in text:
        print("FAIL: Missing latest_instruction_checkpoint.pt reference")
        return False
        
    # Verify Generation Examples exist
    if "PRETRAINED OUTPUT" not in text or "INSTRUCTION TUNED OUTPUT" not in text:
        print("FAIL: Missing generation examples")
        return False
        
    print("PASS: Final report generated and verified successfully.")
    return True

if __name__ == "__main__":
    verify_report()
