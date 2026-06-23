# Dataset Split Report: Train & Validation

## Overview
This report details the final dataset splits generated for the GPT pre-training pipeline. The dataset consists of a mathematically exact 90/10 split extracted from the randomized `final_dataset.bin`. Both output files utilize highly optimized `np.uint32` token mapping.

## Dataset Details

### 1. Training Dataset (`mixed/train.bin`)
- **Purpose**: Primary corpus for GPT model optimization and weight updates.
- **Split Ratio**: 90%
- **File Size**: 2.08 GB
- **Total Tokens**: 557,044,531
- **Data Type**: `uint32`
- **Data Structure**: Shuffled 2048-token chunks sequentially compiled from WikiText, TinyStories, and OpenWebText.

### 2. Validation Dataset (`mixed/val.bin`)
- **Purpose**: Evaluation metric calculation to monitor generalization and prevent overfitting.
- **Split Ratio**: 10%
- **File Size**: 0.23 GB (~236 MB)
- **Total Tokens**: 61,893,837
- **Data Type**: `uint32`
- **Data Structure**: Shuffled 2048-token chunks sequentially compiled from WikiText, TinyStories, and OpenWebText.

## Summary
- **Total Processed Tokens**: **618,938,368**
- **Integrity**: Verified. No data corruption or memory leaks during the split extraction. The sum of `train.bin` + `val.bin` exactly matches the parent file token count.
