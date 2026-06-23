import re
import os
from pathlib import Path
from rich.progress import (
    Progress,
    SpinnerColumn,
    BarColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)


# ====================================================
# DATASET FILES
# ====================================================

DATASETS = [
    "dataset/tinystories.txt",
    "dataset/wikitext.txt",
    "dataset/openwebtext.txt"
]


# ====================================================
# CLEAN FUNCTION
# ====================================================

def clean_line(line):
    # --------------------------------------------
    # Remove URLs
    # --------------------------------------------
    line = re.sub(r"https?://\S+|www\.\S+", "", line)

    # --------------------------------------------
    # Remove HTML Tags
    # --------------------------------------------
    line = re.sub(r"<.*?>", "", line)

    # --------------------------------------------
    # Normalize Quotes
    # --------------------------------------------
    line = line.replace("“", '"')
    line = line.replace("”", '"')
    line = line.replace("‘", "'")
    line = line.replace("’", "'")

    # --------------------------------------------
    # Remove Non-Printable Characters
    # --------------------------------------------
    line = re.sub(r"[^\x20-\x7E]", "", line)

    # --------------------------------------------
    # Replace Tabs
    # --------------------------------------------
    line = line.replace("\t", " ")

    # --------------------------------------------
    # Remove Multiple Spaces
    # --------------------------------------------
    line = re.sub(r" +", " ", line)

    return line.strip()


# ====================================================
# PROCESS FILE
# ====================================================

def process_file(file_path):

    print("\n" + "=" * 60)
    print(f"Processing: {file_path}")
    print("=" * 60)

    path = Path(file_path)

    if not path.exists():
        print(f"File {file_path} not found. Skipping...")
        return

    before_count = 0
    after_count = 0

    temp_path = path.with_suffix(".tmp")
    total_size = os.path.getsize(path)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeRemainingColumn(),
        TimeElapsedColumn(),
    ) as progress:
        
        task = progress.add_task(f"[cyan]Cleaning {path.name}...", total=total_size)

        with open(path, "r", encoding="utf-8", errors="ignore") as f_in, \
             open(temp_path, "w", encoding="utf-8") as f_out:

            for line in f_in:
                line_bytes = len(line.encode("utf-8", errors="ignore"))
                before_count += len(line)
                cleaned = clean_line(line)
                if cleaned:
                    cleaned += "\n"
                    f_out.write(cleaned)
                    after_count += len(cleaned)
                
                progress.advance(task, line_bytes)

    removed_count = before_count - after_count

    temp_path.replace(path)

    print(
        f"Characters Before Cleaning : "
        f"{before_count:,}"
    )

    print(
        f"Characters After Cleaning  : "
        f"{after_count:,}"
    )

    print(
        f"Characters Removed         : "
        f"{removed_count:,}"
    )


# ====================================================
# MAIN
# ====================================================

if __name__ == "__main__":

    print("\nSTARTING DATASET CLEANING")

    for dataset in DATASETS:

        process_file(dataset)

    print("\n" + "=" * 60)
    print("DATASET CLEANING COMPLETED")
    print("=" * 60)