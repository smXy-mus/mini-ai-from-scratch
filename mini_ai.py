import argparse
import json
from pathlib import Path

import torch

from datasets import load_texts
from model import GPT, GPTConfig
from tokenizer import ByteBPETokenizer
from training.trainer import train
from training.checkpoint import load_checkpoint, read_checkpoint
from inference import generate


def _tokenizer_from_state(state):
    if state.get("tokenizer") is not None:
        return ByteBPETokenizer.from_dict(state["tokenizer"])
    legacy_path = state.get("tokenizer_path")
    if not legacy_path or not Path(legacy_path).is_file():
        raise SystemExit(
            "Tokenizer is missing from this legacy checkpoint. Restore its tokenizer.json."
        )
    return ByteBPETokenizer.load(legacy_path)


def main():
    parser = argparse.ArgumentParser(prog="mini-ai")
    sub = parser.add_subparsers(dest="command", required=True)

    train_parser = sub.add_parser("train")
    train_parser.add_argument("--config", default="config/tiny.json")
    train_parser.add_argument("--data", required=True)
    train_parser.add_argument("--output", default="checkpoints")
    train_parser.add_argument("--max-steps", type=int)
    train_parser.add_argument("--resume")
    train_parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")

    chat_parser = sub.add_parser("chat")
    chat_parser.add_argument("--checkpoint", default="checkpoints/latest.pt")
    chat_parser.add_argument("--max-new-tokens", type=int, default=100)

    args = parser.parse_args()
    if args.command == "train":
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        texts = load_texts(args.data)
        if not texts:
            raise SystemExit("Dataset is empty.")
        device = None if args.device == "auto" else args.device
        train(texts, cfg, args.output, args.max_steps, args.resume, device=device)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = read_checkpoint(args.checkpoint, map_location=device)
    model = GPT(GPTConfig(**state["model_config"])).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    tokenizer = _tokenizer_from_state(state)

    print("Mini AI запущена локально. /exit — выход.")
    history = ""
    while True:
        try:
            message = input("Ты: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message == "/exit":
            break
        history += f"\nПользователь: {message}\nАссистент:"
        answer = generate(model, tokenizer, history, args.max_new_tokens)
        answer = answer.split("\nПользователь:")[0].strip()
        print("AI:", answer)
        history += " " + answer


if __name__ == "__main__":
    main()
