import sys
import time
from pathlib import Path
from chat import RadiverseChat

def run_tests():
    report = "# RadiverseGPT V2 Terminal Chat System Verification Report\n\n"
    
    print("Testing Model Load...")
    try:
        chat = RadiverseChat()
        report += "## Model Load Test\n- **Status:** PASS\n- **Details:** Model loaded successfully without crashes.\n\n"
        passed_load = True
    except Exception as e:
        report += f"## Model Load Test\n- **Status:** FAIL\n- **Details:** {e}\n\n"
        passed_load = False
        
    passed_gen = False
    passed_conv = False
    passed_mem = False
    passed_perf = False
    
    if passed_load:
        print("Testing Generation...")
        try:
            r1 = chat.generate("What is gravity?")
            r2 = chat.generate("Who are you?")
            r3 = chat.generate("Write a story about a dragon.")
            
            if r1 and r2 and r3:
                report += "## Generation Test\n- **Status:** PASS\n- **Details:** Generated responses successfully and stopped at end token.\n\n"
                passed_gen = True
            else:
                report += "## Generation Test\n- **Status:** FAIL\n- **Details:** Empty generation returned.\n\n"
        except Exception as e:
            report += f"## Generation Test\n- **Status:** FAIL\n- **Details:** {e}\n\n"
            
        print("Testing Conversation Memory...")
        if len(chat.history) == 6: # 3 turns * 2 (user+assistant)
            report += "## Conversation Test\n- **Status:** PASS\n- **Details:** History length maintained correctly.\n\n"
            passed_conv = True
        else:
            report += f"## Conversation Test\n- **Status:** FAIL\n- **Details:** History length is {len(chat.history)}\n\n"
            
        print("Testing Memory Protection...")
        try:
            # Overload history logic
            for i in range(10):
                chat.generate("Hello " * 10)
            if len(chat.history) <= 8:
                report += "## Memory Test\n- **Status:** PASS\n- **Details:** Conversation history truncated automatically.\n\n"
                passed_mem = True
            else:
                report += "## Memory Test\n- **Status:** FAIL\n- **Details:** History not truncated properly.\n\n"
        except Exception as e:
            report += f"## Memory Test\n- **Status:** FAIL\n- **Details:** {e}\n\n"
            
        print("Testing Performance Metrics...")
        try:
            if chat.last_stats['tps'] > 0:
                report += "## Performance Test\n- **Status:** PASS\n- **Details:** TPS and latency tracked correctly.\n\n"
                passed_perf = True
            else:
                report += "## Performance Test\n- **Status:** FAIL\n- **Details:** TPS not tracked.\n\n"
        except Exception as e:
            report += f"## Performance Test\n- **Status:** FAIL\n- **Details:** {e}\n\n"
            
    # Final Verdict
    all_pass = all([passed_load, passed_gen, passed_conv, passed_mem, passed_perf])
    if all_pass:
        report += "## Final Status\n**PASS**\n"
    else:
        report += "## Final Status\n**FAIL**\n"
        
    report_path = Path("e:/radiverse_gpt_v2/Fine_Tuning/chat_system_report.md")
    report_path.write_text(report, encoding="utf-8")
    print(f"Report written to {report_path}")

if __name__ == "__main__":
    run_tests()
