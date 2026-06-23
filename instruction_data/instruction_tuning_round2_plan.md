# Instruction Tuning Round 2 Plan

## Overview
- **Dataset Size**: 10000 samples
- **Format**: Unified JSON (`instruction`, `input`, `output` & `user`, `assistant`)

## Logistics Estimate
- **Expected Epoch Time**: ~1.5 hours on RTX 4050 (based on previous run scaling).
- **Expected VRAM Usage**: ~4.2 GB (Using AMP, AdamW, BS=2, GradAcc=8).

## Expected Improvement Areas
- **Factual QA**: Massive boost due to 8,000 new Alpaca/Dolly QA samples.
- **Assistant Persona**: Strong adherence to RadiverseGPT V2 identity.
- **Formatting**: Better instruction following without infinite repetition.

## Expected Risks
- Catastrophic forgetting of story generation (though mitigated by keeping original 1800 samples in the merged dataset).
- Hallucination on complex coding topics if Alpaca samples are noisy.
