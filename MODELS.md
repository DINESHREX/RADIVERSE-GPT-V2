# RadiverseGPT V2: Model Weights

Due to GitHub's file size limits, the actual PyTorch checkpoint files (`.pt` and `.pth`) are excluded from this repository via `.gitignore`. 

## How to Reproduce the Models

You can recreate the entire model lifecycle by running the pipeline scripts in the following order:

1. **Build the Vocabulary:**
   Run `tokenizer/train_tokenizer.py` to generate `tokenizer.json` from your raw text data.

2. **Tokenize the Dataset:**
   Run `tokenized/tokenize_datasets.py` to convert raw text into `.bin` tensor files.

3. **Pre-train the Base Model:**
   Run `training/train.py` (ensure you have CUDA configured). This will generate the foundational `checkpoints/best_model.pt`.

4. **Instruction Tuning:**
   Once pre-training is complete, run `Fine_Tuning/train_instruction.py` to generate `Fine_Tuning/checkpoints/best_instruction_model.pt`.

If you already have a copy of the checkpoints backed up locally, place the base model in the `checkpoints/` directory, and the instruction-tuned model in the `Fine_Tuning/checkpoints/` directory.
