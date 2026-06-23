# Round 2 Loss Mask Validation Report

- **User Tokens Masked**: PASS
- **Assistant Tokens Trained**: PASS
- **Padding Masked**: PASS

The dataloader effectively assigns `loss_mask = 0` to user prompt tokens and padding tokens, and `loss_mask = 1` to assistant tokens. Target labels are correctly shifted by -1.
