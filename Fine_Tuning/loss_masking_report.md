# Loss Masking Validation Report

## Configuration
- **Assistant Token ID:** 32001

## Example Sample
**Raw Sample:** `{"instruction": "What is AI?", "input": "", "output": "AI is the simulation of human intelligence."}`

### Input IDs
`[32000, 572, 92, 21, 29, 20, 32001, 21, 29, 92, 75, 23593, 1055, 131, 3450, 7916, 9, 32002, 0, 0, 0, 0, 0]` *(shown with 5 padding tokens)*

### Labels
`[-100, -100, -100, -100, -100, -100, 21, 29, 92, 75, 23593, 1055, 131, 3450, 7916, 9, 32002, -100, -100, -100, -100, -100, -100]` *(shifted by 1; -100 = ignored)*

### Loss Mask
`[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]` *(0 = ignore, 1 = train)*

### Attention Mask
`[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]` *(1 = real, 0 = pad)*

## Validation Results
- **Test 1: Assistant tokens contribute loss:** PASSED
- **Test 2: User tokens ignored:** PASSED
- **Test 3: Padding ignored:** PASSED
- **Test 4: Mask length equals sequence length:** PASSED
- **Test 5: Labels length equals sequence length:** PASSED
- **Test 6: Attention mask valid:** PASSED

## Final Status
**PASS**
