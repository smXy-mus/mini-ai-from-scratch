# Architecture

The model is a decoder-only Transformer initialized randomly. Byte-level BPE learns merge rules from the supplied corpus and always supports arbitrary UTF-8 input. Transformer blocks use pre-normalized causal multi-head self-attention and GELU feed-forward layers. The output projection shares weights with token embeddings.

Training minimizes next-token cross entropy with AdamW and gradient clipping. Checkpoints store model weights, optimizer state, step, epoch, model configuration and tokenizer location. A small model and tiny corpus are useful for pipeline verification only; coherent language generation requires much more data and compute.
