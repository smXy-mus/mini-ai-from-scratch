# Architecture

The model is a decoder-only Transformer initialized randomly. Byte-level BPE learns merge rules from the supplied corpus and always supports arbitrary UTF-8 input. Transformer blocks use pre-normalized causal multi-head self-attention and GELU feed-forward layers. The output projection shares weights with token embeddings.

Training minimizes next-token cross entropy with AdamW and gradient clipping.

## Portable checkpoint format

Checkpoint format v2 stores:
- model tensors and the exact model configuration;
- optimizer state, global step and epoch;
- the complete BPE merge table;
- random-number generator state.

A checkpoint no longer depends on an absolute tokenizer path. This is required for moving a training run between devices. Resume always uses the tokenizer stored in the checkpoint and rejects incompatible model architecture settings instead of silently rebuilding a different vocabulary.

Older checkpoints are supported only when their original tokenizer JSON file is still available at the recorded path.

## Cross-platform direction

Windows remains supported through the Python/PyTorch training and chat commands. Android is a first-class target: it needs local dataset import, on-device training, resumable checkpoints, and offline chat. The mobile runtime must preserve the same tokenizer and model tensor semantics so checkpoints can move between Android and Windows.

A tiny randomly initialized model and a tiny corpus verify the software pipeline only. Useful conversational behavior requires substantially more original training data, compute, and evaluation.
