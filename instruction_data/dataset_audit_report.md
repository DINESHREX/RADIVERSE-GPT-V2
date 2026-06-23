# RadiverseGPT V2 - Phase 1 Dataset Audit Report

## 1. Dataset Summary
- **Total Raw Samples Loaded:** 4000
- **Cleaned Unique Samples:** 2278

## 2. Train/Validation Split
- **Training Set:** 2050 samples (90%) -> `train_instruction.json`
- **Validation Set:** 228 samples (10%) -> `val_instruction.json`
- *Deterministic random seed (42) applied for reproducibility.*

## 3. Quality Issues Detected
- **Exact Duplicates Removed:** 1722
- **Missing Instructions:** 0
- **Missing Outputs:** 0
- **Empty Samples:** 0
- **Invalid JSON Records:** 0
- **Extremely Short (<10 tokens):** 0
- **Extremely Long (>1024 tokens):** 23

## 4. Category Distribution
| Category | Count | Percentage |
|----------|-------|------------|
| QA | 1323 | 58.1% |
| Storytelling | 605 | 26.6% |
| Other | 309 | 13.6% |
| Instruction Following | 38 | 1.7% |
| Conversation | 3 | 0.1% |

## 5. Token Length Statistics (Tokenizer Accurate)
- **Average Prompt Length:** 62.6 tokens
- **Average Response Length:** 104.9 tokens
- **Average Total Sequence:** 167.5 tokens
- **95th Percentile Sequence Length:** 380.2 tokens

### Extremes
- **Shortest Sample:** 15 tokens
  > "User: is security a great career\nAssistant: yes..."
- **Longest Sample:** 3532 tokens
  > "User: Given this paragraph about Indiana Jones, tell me who starred in the franchise films with Harr..."

## 6. Recommended Fine-Tuning Settings
Based on the dataset distribution and your RTX 4050 (6GB VRAM) constraints, the following parameters are strongly recommended for Phase 3:

- **Recommended MAX_LENGTH:** `512` (Covers >95% of samples without extreme padding waste).
- **Recommended Batch Size:** `2` (With Gradient Accumulation Steps = `8` to achieve an effective batch size of 16).
- **Recommended Learning Rate:** `5e-5` (Optimal for instruction tuning to avoid catastrophic forgetting).
- **Gradient Checkpointing:** `DISABLED` (Dataset is small enough and context length is well within VRAM limits).
