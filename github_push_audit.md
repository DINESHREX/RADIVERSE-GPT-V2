# Repository Audit: RadiverseGPT V2

## Overview
This audit identifies the structure of the project prior to pushing it to GitHub. Large artifacts, caching directories, and virtual environments have been identified for exclusion.

### 1. Source Code & Scripts
- `chat.py`
- `config.py`
- `benchmark_config.py`
- `count_data.py`
- `dataset_audit.py`
- `encode_instruction_data.py`
- `extract_alpaca_qa.py`
- `extract_dolly_conversation.py`
- `extract_tinystories.py`
- `fix_indent.py`
- `merge_instruction_data.py`
- `model/`
- `evaluation/`
- `tests/`
- `Fine_Tuning/`
- `training/`

### 2. Configuration & Docs
- `requirements.txt`
- `audit_report.txt`

### 3. Datasets & Caching (TO BE EXCLUDED OR PARTIALLY EXCLUDED)
- `data/`
- `dataset/`
- `instruction_data/`
- `mixed/`
- `tokenized/`
- `tokenizer/`

### 4. Checkpoints & Large Artifacts (TO BE EXCLUDED)
- `checkpoints/`
- `Fine_Tuning/checkpoints/`

### 5. Virtual Environments & Logs (TO BE EXCLUDED)
- `radiverse_venv/`
- `__pycache__/`
- `logs/`
- `report/`
