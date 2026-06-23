with open("training/train.py", "r", encoding="utf-8") as f:
    lines = f.readlines()

for i in range(227, 301):
    if lines[i].startswith("            ") and not lines[i].startswith("                "):
        lines[i] = "    " + lines[i]

with open("training/train.py", "w", encoding="utf-8") as f:
    f.writelines(lines)
print("Indentation fixed.")
