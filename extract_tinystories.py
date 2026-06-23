from datasets import load_dataset
import json

print("Loading TinyStories...")

dataset = load_dataset("roneneldan/TinyStories")

stories = (
    dataset["train"]
    .shuffle(seed=42)
    .select(range(500))
)

story_examples = []

for story in stories:

    story_examples.append({
        "instruction": "Tell me a short story.",
        "response": story["text"]
    })

with open(
    "instruction_data/stories_500.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        story_examples,
        f,
        indent=2,
        ensure_ascii=False
    )

print("Saved stories_500.json")
print("Total Stories:", len(story_examples))