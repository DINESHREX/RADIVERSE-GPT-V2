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
# PROJECT ROOT PATH
# ====================================================
# This ensures paths always work no matter where you run the script from
PROJECT_ROOT = Path(__file__).parent.parent


# ====================================================
# INPUT DATASETS
# ====================================================

DATASETS = [
    PROJECT_ROOT / "dataset" / "tinystories.txt",
    PROJECT_ROOT / "dataset" / "wikitext.txt",
    PROJECT_ROOT / "dataset" / "openwebtext.txt"
]


# ====================================================
# OUTPUT FILE
# ====================================================

OUTPUT_FILE = (
    PROJECT_ROOT / "tokenizer" / "combined_cleaned.txt"
)


# ====================================================
# COMBINE DATASETS
# ====================================================

def combine_datasets():

    total_characters = 0
    total_lines = 0

    output_path = Path(OUTPUT_FILE)
    
    # 1. FIX: Ensure output directory exists before opening file to prevent FileNotFoundError
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("COMBINING DATASETS")
    print("=" * 60)

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as outfile:

        for dataset_path in DATASETS:

            # 2. FIX: Check if dataset file exists to prevent FileNotFoundError
            if not dataset_path.exists():
                print(f"\nWarning: {dataset_path.name} not found. Skipping.")
                continue

            print(
                f"\nProcessing: "
                f"{dataset_path.name}"
            )

            dataset_chars = 0
            dataset_lines = 0
            
            # For the progress bar
            total_size = os.path.getsize(dataset_path)

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeRemainingColumn(),
                TimeElapsedColumn(),
            ) as progress:
                
                task = progress.add_task(f"[cyan]Combining {dataset_path.name}...", total=total_size)

                with open(
                    dataset_path,
                    "r",
                    encoding="utf-8",
                    errors="ignore"
                ) as infile:

                    for line in infile:

                        outfile.write(line)

                        dataset_chars += len(line)
                        dataset_lines += 1
                        
                        # Update progress bar
                        line_bytes = len(line.encode("utf-8", errors="ignore"))
                        progress.advance(task, line_bytes)

            total_characters += dataset_chars
            total_lines += dataset_lines

            print(
                f"Lines      : "
                f"{dataset_lines:,}"
            )

            print(
                f"Characters : "
                f"{dataset_chars:,}"
            )

    print("\n" + "=" * 60)
    print("COMBINATION COMPLETED")
    print("=" * 60)

    print(
        f"Total Lines      : "
        f"{total_lines:,}"
    )

    print(
        f"Total Characters : "
        f"{total_characters:,}"
    )

    print(
        f"\nOutput File:"
    )

    print(
        f"{OUTPUT_FILE}"
    )

    print("=" * 60)


# ====================================================
# MAIN
# ====================================================

if __name__ == "__main__":

    combine_datasets()