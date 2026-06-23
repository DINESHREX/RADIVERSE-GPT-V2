# Phase 5 - Decoder Forensics

### Prompt: What is Python?
ID: 30644 | Str: 'Python'
ID: 92 | Str: 'is'
ID: 74 | Str: 'an'
ID: 869 | Str: 'open'
ID: 8 | Str: '-'
ID: 5841 | Str: 'source'
ID: 30644 | Str: 'Python'
ID: 15337 | Str: 'program'
ID: 1601 | Str: 'ming'
ID: 4170 | Str: 'language'
ID: 751 | Str: 'used'
ID: 159 | Str: 'for'
ID: 30644 | Str: 'Python'
ID: 9 | Str: '.'
ID: 30644 | Str: 'Python'
ID: 92 | Str: 'is'
ID: 47 | Str: 'a'
ID: 30644 | Str: 'Python'
ID: 15337 | Str: 'program'
ID: 1601 | Str: 'ming'

**Stream Decode Result:** Pythonisanopen-sourcePythonprogramminglanguageusedforPython.PythonisaPythonprogramming
**Batch Decode Result:** Python is an open - source Python program ming language used for Python . Python is a Python program ming

### Prompt: Write a dragon story.
ID: 214 | Str: 'Once'
ID: 224 | Str: 'upon'
ID: 47 | Str: 'a'
ID: 183 | Str: 'time'
ID: 7 | Str: ','
ID: 185 | Str: 'there'
ID: 86 | Str: 'was'
ID: 47 | Str: 'a'
ID: 184 | Str: 'little'
ID: 223 | Str: 'girl'
ID: 277 | Str: 'named'
ID: 136 | Str: 'Lily'
ID: 9 | Str: '.'
ID: 106 | Str: 'She'
ID: 278 | Str: 'loved'
ID: 78 | Str: 'to'
ID: 157 | Str: 'play'
ID: 424 | Str: 'outside'
ID: 133 | Str: 'with'
ID: 104 | Str: 'her'

**Stream Decode Result:** Onceuponatime,therewasalittlegirlnamedLily.Shelovedtoplayoutsidewithher
**Batch Decode Result:** Once upon a time , there was a little girl named Lily . She loved to play outside with her

### Conclusion
Batch decode is absolutely required for BPE tokenizers that do not map spaces perfectly at the byte level.
