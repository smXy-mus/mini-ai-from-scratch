# Mini AI browser runtime (Windows and Android)

This directory contains the shared TensorFlow.js engine used by the Android WebView app and desktop browsers.

## Run on Windows

1. Install Node.js (only needed to fetch the local runtime once).
2. In the repository root run:

```powershell
npm install --prefix .build-tfjs --no-audit --no-fund @tensorflow/tfjs@4.22.0
Copy-Item .build-tfjs/node_modules/@tensorflow/tfjs/dist/tf.min.js web/tf.min.js
py -m http.server 8000 -d web
```

3. Open `http://localhost:8000` in a modern browser.
4. Import TXT/JSONL training text, train, and export a checkpoint JSON. The same checkpoint format can be opened in the Android app.

## Android

The Android app packages this exact browser runtime and TensorFlow.js bundle into its APK. It works offline after installation. The Android Gradle workflow copies these files from `web/` into the app assets before building.

## Model details

- Decoder-only Transformer initialized from random values.
- Byte-level BPE tokenizer trained from imported text.
- Causal self-attention, layer normalization, GELU MLP, tied token embedding/output projection.
- Next-token cross-entropy and Adam optimizer.
- JSON checkpoint includes model config, tokenizer merges, model tensors, optimizer tensors, and training step.

This is an experimental tiny model intended to validate on-device training and checkpoint interchange. It is not a pretrained assistant and will not produce useful general conversation without substantial training data and compute. Its checkpoint format is separate from the legacy PyTorch checkpoint format until a verified converter is implemented.
