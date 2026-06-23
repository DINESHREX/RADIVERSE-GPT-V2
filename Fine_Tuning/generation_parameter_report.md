# Generation Parameter Report

1. `temperature = 0.7`: Best balance between deterministic factual QA and creative story generation.
2. `top_k = 40`: Prevents sampling from the long tail of incorrect tokens.
3. `top_p = 0.90`: Nucleus sampling ensures dynamic vocabulary while avoiding pure randomness.
4. `repetition_penalty = 1.10`: Strong enough to break loops, but low enough not to destroy grammar. Must exclude special tokens.
