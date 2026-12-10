# Mini AI From Scratch

A small decoder-only Transformer trained from random initialization with PyTorch. No pretrained weights or hosted LLM APIs are used.

## Status

The first milestone provides a byte-level BPE tokenizer, a GPT-style decoder, a resumable training loop, text generation, dataset loading, and tests. The model is intentionally small and educational; meaningful language ability requires substantially more data and compute.

## Quick start

```powershell
py -3.11 -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m mini_ai train --config config/tiny.json --data datasets/sample.txt
python -m mini_ai chat --checkpoint checkpoints/latest.pt
```

For a CPU smoke test, use `--max-steps 20`. CUDA is selected automatically when available. See `docs/QUICKSTART.md` for details.

## Project layout

- `model/`: decoder-only Transformer
- `tokenizer/`: trainable byte-level BPE tokenizer
- `training/`: dataset batching, metrics, checkpoints, training loop
- `inference/`: sampling and generation
- `datasets/`: dataset readers and a tiny original sample corpus
- `config/`: model and training defaults
- `tests/`: unit and smoke tests
- `docs/`: setup and design notes

## License

MIT
