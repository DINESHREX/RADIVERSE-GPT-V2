# Tokenizer Forensics Report

## Vocabulary
- Vocab Size: 32003
- <|user|> ID: 32000
- <|assistant|> ID: 32001
- <|end|> ID: 32002

## Encoding/Decoding Tests
- "Hello world" -> matches original: False
- Encoded: [1082, 960, 1990, 173, 138, 20]
- Decoded: 'Hello world Who are you ?'
- Whitespace loss detected: True (Original: 'A  B   C', Decoded: 'A B C')

## Issues Found
- Whitespace handling fails!
- Special tokens present.
