# Root Cause Analysis

### Issue #1: BPE Decoder Spacing Collapse
- **Severity**: Critical
- **Confidence**: 100%
- **Impact**: Outputs appear broken (`Adragonlived`) because `chat.py` decodes ID-by-ID.

### Issue #2: Dataset Capacity Overload
- **Severity**: High
- **Confidence**: 95%
- **Impact**: 71M parameters cannot losslessly memorize 10,000 deep factual QA samples and 1,800 stories simultaneously. It generalizes toward the dominant QA/Python data.

### Issue #3: Overly Constrictive Inference Settings
- **Severity**: Medium
- **Confidence**: 90%
- **Impact**: Temp=0.7 chokes diversity, making every story prompt follow the exact same greedy path.
