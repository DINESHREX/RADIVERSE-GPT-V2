import json
from pathlib import Path

DATA_DIR = Path("instruction_data")

ALPACA_FILE = DATA_DIR / "alpaca_qa_1000.json"
DOLLY_FILE = DATA_DIR / "dolly_conversation_500.json"
STORIES_FILE = DATA_DIR / "stories_500.json"

OUTPUT_FILE = DATA_DIR / "merged_instruction.json"

merged_data = []

# ==========================================
# ALPACA
# ==========================================

print("Loading Alpaca...")

with open(ALPACA_FILE, "r", encoding="utf-8") as f:
    alpaca = json.load(f)

for row in alpaca:

    instruction = row["instruction"].strip()
    input_text = row["input"].strip()
    output = row["output"].strip()

    if input_text:
        user_text = f"{instruction}\n\n{input_text}"
    else:
        user_text = instruction

    merged_data.append({
        "user": user_text,
        "assistant": output
    })

print(f"Alpaca Added: {len(alpaca)}")


# ==========================================
# DOLLY
# ==========================================

print("Loading Dolly...")

with open(DOLLY_FILE, "r", encoding="utf-8") as f:
    dolly = json.load(f)

for row in dolly:

    instruction = row["instruction"].strip()
    context = row["context"].strip()
    response = row["response"].strip()

    if context:
        user_text = f"{instruction}\n\n{context}"
    else:
        user_text = instruction

    merged_data.append({
        "user": user_text,
        "assistant": response
    })

print(f"Dolly Added: {len(dolly)}")


# ==========================================
# TINYSTORIES
# ==========================================

print("Loading TinyStories...")

with open(STORIES_FILE, "r", encoding="utf-8") as f:
    stories = json.load(f)

for row in stories:

    instruction = row["instruction"].strip()
    response = row["response"].strip()

    merged_data.append({
        "user": instruction,
        "assistant": response
    })

print(f"TinyStories Added: {len(stories)}")


# ==========================================
# SAVE
# ==========================================

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        merged_data,
        f,
        indent=2,
        ensure_ascii=False
    )

print("\n====================================")
print("Merge Completed Successfully")
print("====================================")

print(f"Total Examples: {len(merged_data)}")
print(f"Saved To: {OUTPUT_FILE}")