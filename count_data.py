import json

with open(
    "instruction_data/merged_instruction.json",
    "r",
    encoding="utf-8"
) as f:

    data = json.load(f)

print("Total:", len(data))

print("\nFirst Example:")
print(data[0])

print("\nLast Example:")
print(data[-1])