import argparse
import json
from pathlib import Path

import torch

from datasets import load_texts
from inference import generate
from model import GPT, GPTConfig
from tokenizer import ByteBPETokenizer
from training.checkpoint import load_checkpoint, resolve_tokenizer_path
from training.trainer import train


def main():
    parser = argparse.ArgumentParser(prog="mini-ai")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--config", default="config/tiny.json")
    train_parser.add_argument("--data", required=True)
    train_parser.add_argument("--output", default="checkpoints")
    train_parser.add_argument("--max-steps", type=int)
    train_parser.add_argument("--resume")

    chat_parser = subparsers.add_parser("chat")
    chat_parser.add_argument("--checkpoint", default="checkpoints/latest.pt")
    chat_parser.add_argument("--max-new-tokens", type=int, default=100)
    chat_parser.add_argument("--temperature", type=float, default=0.8)
    chat_parser.add_argument("--top-k", type=int, default=40)
    chat_parser.add_argument("--top-p", type=float, default=0.9)

    args = parser.parse_args()
    if args.command == "train":
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        texts = load_texts(args.data)
        if not texts:
            raise SystemExit("Dataset is empty.")
        train(texts, config, args.output, args.max_steps, args.resume)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**state["model_config"])).to(device)
    model.load_state_dict(state["model"])
    tokenizer_path = resolve_tokenizer_path(
        args.checkpoint, state["tokenizer_path"]
    )
    tokenizer = ByteBPETokenizer.load(tokenizer_path)

    print("Mini AI локально запущена. /exit — выход.")
    print(
        f"Параметры генерации: temperature={args.temperature}, "
        f"top_k={args.top_k}, top_p={args.top_p}"
    )
    history = ""
    while True:
        try:
            message = input("Ты: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message == "/exit":
            break
        history += f"\nПользователь: {message}\nАссистент:"
        answer = generate(
            model,
            tokenizer,
            history,
            args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
        answer = answer.split("\nПользователь:")[0].strip()
        print("AI:", answer)
        history += " " + answer


if __name__ == "__main__":
    main()
