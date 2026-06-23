import sys
import os
from pathlib import Path
sys.path.append(str(Path(__file__).parent))
from chat import RadiverseChat

def run_benchmark():
    prompts = [
        "Who are you?",
        "What is Python?",
        "What is Gravity?",
        "Explain SQL.",
        "Explain Machine Learning.",
        "Write a Dragon Story.",
        "Write a Pirate Story.",
        "Tell me a Joke.",
        "Summarize AI in 3 sentences."
    ]
    
    print("Loading model for benchmarking...")
    chat = RadiverseChat()
    chat.suppress_streaming = True
    
    report = "# RadiverseGPT V2 Instruction Benchmark (v1.0)\n\n"
    report += f"**Model Checked:** {chat.checkpoint_path.name}\n\n"
    
    for i, p in enumerate(prompts):
        print(f"Running prompt {i+1}/{len(prompts)}: {p}")
        chat.history = [] # Reset history for each independent prompt
        output = chat.generate(p)
        report += f"## Prompt {i+1}: {p}\n"
        report += f"**Response:**\n{output}\n\n---\n\n"
        
    out_file = Path(__file__).parent / "instruction_v1_benchmark.md"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(report)
        
    print(f"Benchmark complete. Report saved to {out_file}")

if __name__ == "__main__":
    run_benchmark()
