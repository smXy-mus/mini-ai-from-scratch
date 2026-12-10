# Windows quick start

Install Python 3.11 (64-bit), open PowerShell in the repository and run:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
python -m mini_ai train --config config/tiny.json --data datasets/sample.txt --max-steps 20
python -m mini_ai chat --checkpoint checkpoints/latest.pt
```

CUDA is used only if a compatible CUDA-enabled PyTorch build and NVIDIA driver are installed; otherwise the code uses CPU. No pretrained weights or network API are used. The sample corpus only verifies that gradients and checkpoints work; it is far too small to teach useful conversation.

Resume training with --resume checkpoints/latest.pt. Supported input files: TXT, JSON, JSONL and CSV.
