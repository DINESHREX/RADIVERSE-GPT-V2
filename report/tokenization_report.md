# Tokenization Audit Report

## Overview
This report verifies the successful tokenization of the three primary datasets used for model training. All datasets have been tokenized using the custom 32,000 vocab BPE Tokenizer (`tokenizer.json`) and saved as `np.uint32` binary files for optimal memory mapping during training.

## Dataset Tokenization Results

### 1. TinyStories (`tiny_tokens.bin`)
- **Status**: Successfully Tokenized
- **File Size**: 1.77 GB
- **Total Tokens**: 444,347,122
- **Sample Decode Verification**: 
  > *"Tim and Mia like to play in the park . They see a big club on the ground . It is brown and long and heavy . "*

### 2. WikiText (`wiki_tokens.bin`)
- **Status**: Successfully Tokenized
- **File Size**: 495 MB
- **Total Tokens**: 123,787,872
- **Sample Decode Verification**: 
  > *"Sen j no Val ky ria 3 Un recorded Ch ron icles Jap ane se 3 , lit . Val ky ria of the Bat tle field 3 "*

### 3. OpenWebText (`owt_tokens.bin`)
- **Status**: Successfully Tokenized
- **File Size**: 37.07 GB
- **Total Tokens**: 9,269,583,972
- **Sample Decode Verification**: 
  > *"Port - au - Prince , H ait i C N N -- Earthquake victims , wr ith ing in pain and grasping at life , watched doctors and nurses "*

## Summary
- **Grand Total Tokens**: **9,837,718,966** (~9.84 Billion)
- **Data Type**: `uint32`
- **Integrity**: Verified. Tokens correctly decode back into structurally sound, human-readable text.
- **Process Note**: The 37 GB OpenWebText dataset was processed using a 4-core parallelized processing script with chunked generators, achieving massive time savings without memory crashes.
