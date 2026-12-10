# Mini AI From Scratch

A small decoder-only Transformer trained from random initialization. The project does not use pretrained model weights or hosted language-model APIs.

## Current status

The Windows/Python milestone contains a byte-level BPE tokenizer, a GPT-style decoder, dataset readers, training, generation and resumable checkpoints. Checkpoint format v2 embeds the tokenizer so a run can be moved without relying on an absolute path.

**Android training and chat are not implemented yet.** The active `mobile-native` branch is preparing portable training state and documenting the LiteRT feasibility work. See [the Android design](docs/MOBILE_DESIGN.md). The Android app will only be called ready after on-device training, inference, save/restore and Windows interchange are tested.

The model is intentionally small and educational. A tiny corpus verifies the software pipeline; it does not teach useful conversation. Coherent behavior requires a much larger, carefully prepared dataset and substantial training.

## Windows quick start

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pytest -q
python -m mini_ai train --config config/tiny.json --data datasets/sample.txt --max-steps 20
python -m mini_ai chat --checkpoint checkpoints/latest.pt
```

For a larger starting configuration, use `config/1m.json`. CUDA is selected automatically when available; use `--device cpu` to force CPU.

Continue an existing run with:

```powershell
python -m mini_ai train --config config/tiny.json --data datasets/sample.txt --resume checkpoints/latest.pt --max-steps 20
```

Resume uses the exact tokenizer stored inside the checkpoint. The requested model architecture must match the checkpoint.

## Project layout

- `model/`: decoder-only Transformer
- `tokenizer/`: byte-level BPE tokenizer
- `training/`: batching, evaluation, optimizer and checkpoints
- `inference/`: text generation and sampling
- `datasets/`: TXT, JSON, JSONL and CSV readers
- `config/`: model and training presets
- `tests/`: tokenizer, model and checkpoint tests
- `docs/`: setup, architecture and mobile design

## License

MIT


## Android app and shared browser engine

The Android project is in `app/`; the shared TensorFlow.js runtime is in `web/`. The Android app bundles the same browser engine used on Windows. It imports local text files, trains a small decoder-only Transformer on-device, chats offline, and exports/imports portable TensorFlow.js JSON checkpoints.

Build the Android debug APK with the GitHub Actions workflow **Android APK**. The workflow downloads the pinned TensorFlow.js 4.22.0 browser bundle, checks JavaScript syntax, builds the APK, uploads it as an Actions artifact, and commits the APK to `builds/MiniAI-Android-debug.apk` on this branch.

Run the shared engine on Windows by following [web/README.md](web/README.md).

**Compatibility note:** the TensorFlow.js checkpoint format (`mini-ai-tfjs-v1`) is shared between the Android app and Windows browser runtime. It is not yet a converter for the legacy PyTorch `latest.pt` checkpoint. The two formats must not be mixed.
