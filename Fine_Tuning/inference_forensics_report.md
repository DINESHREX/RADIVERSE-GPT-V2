# Phase 4 - Inference Forensics

**Current Generation Config:**
- Temperature: 0.7
- Top-K: 40
- Top-P: 0.9
- Repetition Penalty: 1.10

### Analysis
- **Temperature (0.7):** Too low for a 71M model to maintain diversity; forces greedy collapse.
- **Top-K (40) / Top-P (0.9):** Standard, but combined with low temperature, chokes creative generation.
- **Repetition Penalty (1.10):** Slightly aggressive on a small model; forces unnatural word choices when repeating common grammatical particles.
- **Decoding Logic:** Streaming `tokenizer.decode([idx])` destroys BPE space information resulting in merged words.

**Conclusion:** Inference settings are heavily contributing to the perceived "poor quality" by artificially collapsing the output distribution and ruining spaces.
