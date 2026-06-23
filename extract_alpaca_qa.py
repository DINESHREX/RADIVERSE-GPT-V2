from datasets import load_dataset
import random
import json

dataset = load_dataset("tatsu-lab/alpaca")
train_data = dataset["train"]

qa_examples = []

keywords = [
    "what",
    "how",
    "why",
    "when",
    "where",
    "which",
    "who",
    "explain",
    "describe",
    "define"
]

for row in train_data:

    instruction = row["instruction"].lower().strip()

    if any(
        instruction.startswith(k)
        for k in keywords
    ):

        qa_examples.append({
            "instruction": row["instruction"],
            "input": row["input"],
            "output": row["output"]
        })

print("Found:", len(qa_examples))

random.seed(42)
random.shuffle(qa_examples)

qa_examples = qa_examples[:1000]

with open(
    "instruction_data/alpaca_qa_1000.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        qa_examples,
        f,
        indent=2,
        ensure_ascii=False
    )

print("Saved 1000 QA examples")