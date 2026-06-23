# Radiverse GPT v2 Training Process Report

## Executive Summary
The training of **Radiverse GPT v2** has been successfully completed. The model reached its target of **100,000 steps**, processing a total of **819.2 Million Tokens**. The training run utilized mixed precision and gradient checkpointing on a single CUDA device, achieving high throughput and stable convergence.

## Model Architecture
* **Total Parameters:** 71,627,776 (71.6M)
* **Vocabulary Size:** 32,000
* **Embedding Dimension:** 512
* **Number of Layers:** 12
* **Number of Heads:** 8
* **Head Dimension:** 64
* **Context Block Size:** 2,048 tokens

## Training Configuration
* **Optimizer:** AdamW
* **Learning Rate:** 3.00e-04
* **Weight Decay:** 0.1
* **Gradient Clipping:** Enabled (max_norm=1.0)
* **Mixed Precision (AMP):** Enabled (High VRAM savings)
* **Gradient Checkpointing:** Enabled
* **TF32 Optimization:** Enabled
* **Batch Size:** 2

## Hardware Utilization
* **Device:** CUDA
* **GPU Memory Allocated:** ~1,301.28 MB
* **GPU Memory Reserved:** ~3,568.00 MB
* **Peak GPU Usage:** 2,940.64 MB (Highly optimized for 6GB VRAM GPUs)
* **Training Throughput:** ~6,258 Tokens/sec

## Final Training Metrics
* **Total Steps:** 100,000 / 100,000 (100.00%)
* **Final Train Loss:** 2.8148
* **Final Validation Loss:** 2.8575
* **Best Validation Loss:** 2.8170
* **Final Perplexity:** 17.4181
* **Total Tokens Processed:** 819,200,000

## Training Timeline & Duration
* **Start Time (Step 1,000):** June 13, 2026 - 11:38:06 AM
* **End Time (Step 100,000):** June 17, 2026 - 12:31:40 PM
* **Total Wall-Clock Time:** 96 Hours, 53 Minutes (4 days)
* **Estimated Actual Compute Time:** ~38 Hours 
> *Note: The 96-hour wall-clock span includes all real-world interruptions (manual pauses, laptop sleep cycles, `P4/P5` power-throttling states, and overnight shutdowns). The pure compute time at maximum `P0` performance (6,000+ Tokens/sec) was roughly 38 hours.*

## Output Assets
* **Best Model Checkpoint:** `checkpoints\best_model.pt`
* **Final Step Checkpoint:** `checkpoints\ckpt_step_100000_20260617_123140.pt`

## Conclusion
The model achieved strong convergence, finishing with a highly respectable perplexity score of **17.41** on the validation set. The implementation of the emergency auto-save and pause/resume orchestration allowed the massive 42-hour computing workload to be executed cleanly, recovering from multiple hardware power states without losing gradient integrity. The model weights are now finalized and ready for inference and evaluation.
