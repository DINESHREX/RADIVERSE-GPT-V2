from datasets import load_dataset
import random
import json

print("Loading Dolly Dataset...")

dataset = load_dataset("databricks/databricks-dolly-15k")
train_data = dataset["train"]

conversation_examples = []

good_categories = [
    "open_qa",
    "closed_qa",
    "brainstorming"
]

for row in train_data:

    if row["category"] in good_categories:

        conversation_examples.append({
            "instruction": row["instruction"],
            "context": row["context"],
            "response": row["response"],
            "category": row["category"]
        })

print(f"Found {len(conversation_examples)} conversation examples")

random.seed(42)
random.shuffle(conversation_examples)

conversation_examples = conversation_examples[:500]

with open(
    "instruction_data/dolly_conversation_500.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        conversation_examples,
        f,
        indent=2,
        ensure_ascii=False
    )

print("Saved dolly_conversation_500.json")