# Dataset V3 Report

**Target Size**: 5000 samples
**Actual Size**: 5000 samples

### Distribution
- **QA**: 2000 (40%)
- **Story**: 1500 (30%)
- **Identity**: 750 (15%)
- **Assistant Behavior**: 750 (15%)

**Changes Made:**
- Pruned QA from 8000+ down to 2000 highest-quality samples (removed encyclopedia-length entries).
- Re-balanced story weight to 30% to preserve creative capacity in the 71M parameter bounds.
- Amplified Identity and Assistant behavior mathematically to ensure strict persona adherence without hallucinating 'Python' into conversational greetings.
