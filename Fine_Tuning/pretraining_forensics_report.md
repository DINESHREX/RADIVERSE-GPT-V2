# Pretraining Forensics Report

## Checkpoint Metadata
- Epoch: Unknown
- Val Loss: 2.4561975717544557

## Evaluation
- The pretrained model learned language structure but no instruction-following formatting.
- When prompted with "What is gravity?", it hallucinated spacing characters because it was not trained on QA pairs or chat templates.
