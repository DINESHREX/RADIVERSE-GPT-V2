import os
import json
import random
from pathlib import Path

BASE_DIR = Path("e:/radiverse_gpt_v2/instruction_data")
V2_DATA_PATH = BASE_DIR / "merged_instruction_v2.json"
V4_DATA_PATH = BASE_DIR / "merged_instruction_v4.json"

def build_v4():
    with open(V2_DATA_PATH, 'r', encoding='utf-8') as f:
        v2_data = json.load(f)
        
    qa_samples = []
    story_samples = []
    
    seen_qa = set()
    for item in v2_data:
        q = item.get('instruction', item.get('user', '')).strip()
        a = item.get('output', item.get('assistant', '')).strip()
        
        q_lower = q.lower()
        a_lower = a.lower()
        
        # Identify Stories
        if 'story' in q_lower or 'once upon' in a_lower or 'dragon' in q_lower or 'pirate' in q_lower:
            story_samples.append(item)
        
        # Identify QA
        elif '?' in q_lower or 'explain' in q_lower or 'what is' in q_lower:
            # Strict filtering for high quality QA
            # 1. Output must not be too short or too long
            if 15 < len(a.split()) < 80:
                # 2. Output must not have repetitive typical hallucination phrases
                if "machine learning is a type of machine learning" not in a_lower:
                    if a not in seen_qa:
                        qa_samples.append(item)
                        seen_qa.add(a)
                        
    random.seed(42)
    random.shuffle(qa_samples)
    random.shuffle(story_samples)
    
    final_dataset = []
    
    # 1. QA (2000)
    final_qa = qa_samples[:2000]
    # Fallback if not enough
    if len(final_qa) < 2000:
        final_qa += random.choices(qa_samples, k=2000 - len(final_qa))
    final_dataset.extend(final_qa)
    
    # 2. Story (1500)
    final_story = story_samples[:1500]
    if len(final_story) < 1500:
        final_story += random.choices(story_samples, k=1500 - len(final_story))
    final_dataset.extend(final_story)
    
    # 3. Identity (500)
    identity_qs = ["Who are you?", "Who created you?", "What can you do?", "What are your limitations?"]
    identity_as = [
        "I am RadiverseGPT V2, a helpful AI assistant.",
        "I was created by the engineers at Radiverse.",
        "I can answer questions, explain concepts, write code, and tell creative stories.",
        "I am an AI, so I don't have feelings or real-time internet access, and I can sometimes make mistakes."
    ]
    for _ in range(500):
        idx = random.randint(0, 3)
        final_dataset.append({"instruction": identity_qs[idx], "input": "", "output": identity_as[idx]})
        
    # 4. Assistant Behavior (500)
    assist_qs = ["Can you help me?", "I need assistance.", "Hello!", "Are you there?", "How do you work?"]
    assist_as = [
        "Of course! How can I help you today?",
        "I am here to help. What do you need assistance with?",
        "Hello! How can I assist you today?",
        "Yes, I am here and ready to help.",
        "I process your text input and generate a helpful response based on my training."
    ]
    for _ in range(500):
        idx = random.randint(0, 4)
        final_dataset.append({"instruction": assist_qs[idx], "input": "", "output": assist_as[idx]})
        
    random.shuffle(final_dataset)
    
    with open(V4_DATA_PATH, 'w', encoding='utf-8') as f:
        json.dump(final_dataset, f, indent=2)
        
    print(f"V4 Dataset built successfully with {len(final_dataset)} samples.")
    print(f"QA: {len(final_qa)}, Story: {len(final_story)}, Identity: 500, Assistant: 500")

if __name__ == "__main__":
    build_v4()
