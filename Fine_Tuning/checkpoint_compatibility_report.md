# Checkpoint Compatibility Report

## Compatibility Mechanism
The loader dynamically checks tensor shapes. If `old_tensor.shape != new_tensor.shape`, it copies the old pretrained weights into the `[:old_vocab]` indices of the newly initialized (larger) tensor, preserving all pretraining while allowing new tokens to be learned.

## Resized Tensors:
- `embedding.token_embedding.embedding.weight`
- `lm_head.weight`
