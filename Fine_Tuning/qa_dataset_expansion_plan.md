# QA Dataset Expansion Plan

## Current State
- Current QA Samples: ~670
- QA samples are too short, lack deep factual context, and represent a minority of total tokens trained compared to stories.

## Target
- Recommended QA Samples: 5,000 - 10,000 high-quality, multi-turn examples.

## Distribution Target
- Science: 20%
- Programming: 20%
- AI/ML: 10%
- Mathematics: 10%
- History: 15%
- General Knowledge: 15%
- Conversational Assistant (Personality/Safety): 10%

## Acquisition Strategy
1. **Curate Dolly 15k**: Filter strictly for high-quality, closed-QA, and information extraction.
2. **Curate Alpaca**: Filter for precise, non-hallucinated responses.
3. **Synthetic Generation**: Use a stronger teacher model (like GPT-4/Claude) to generate high-quality instructional responses in specific domains.
