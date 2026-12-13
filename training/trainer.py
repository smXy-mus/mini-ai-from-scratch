import os
import random
import time
from pathlib import Path

import torch

from model import GPT, GPTConfig
from tokenizer import ByteBPETokenizer
from .checkpoint import (
    load_checkpoint,
    resolve_tokenizer_path,
    save_checkpoint,
)


def _batch(data, batch_size, block_size, device):
    # A sequence of block_size + 1 tokens contains one valid input/target pair.
    if len(data) <= block_size:
        raise ValueError(
            "Not enough tokens for block_size; add more text or reduce context."
        )
    starts = torch.randint(0, len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts.tolist()])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts.tolist()])
    return x.to(device), y.to(device)


@torch.no_grad()
def _evaluate(model, data, batch_size, block_size, device):
    was_training = model.training
    model.eval()
    values = []
    try:
        for _ in range(4):
            x, y = _batch(data, batch_size, block_size, device)
            _, loss = model(x, y)
            values.append(loss.item())
    finally:
        model.train(was_training)
    return sum(values) / len(values)


def train(texts, config, output_dir="checkpoints", max_steps=None, resume=None):
    tc = config["training"]
    random.seed(tc.get("seed", 1337))
    torch.manual_seed(tc.get("seed", 1337))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if tc["batch_size"] <= 0:
        raise ValueError("training.batch_size must be positive.")
    if tc.get("epochs", 1) <= 0:
        raise ValueError("training.epochs must be positive.")
    for name, default in (("eval_interval", 10), ("save_interval", 20)):
        if tc.get(name, default) <= 0:
            raise ValueError(f"training.{name} must be positive.")
    if max_steps is not None and max_steps <= 0:
        raise ValueError("max_steps must be a positive integer.")

    if resume:
        resume_path = Path(resume).expanduser()
        state = torch.load(resume_path, map_location=device, weights_only=False)
        if "tokenizer_path" not in state or "model_config" not in state:
            raise ValueError("Checkpoint is missing tokenizer_path or model_config.")
        mc = GPTConfig(**state["model_config"])
        tok_path = resolve_tokenizer_path(resume_path, state["tokenizer_path"])
        tok = ByteBPETokenizer.load(tok_path)
        if tok.vocab_size != mc.vocab_size:
            raise ValueError(
                "Checkpoint tokenizer vocabulary does not match model_config."
            )
    else:
        mc = GPTConfig(**config["model"])
        tok = ByteBPETokenizer.train(texts, mc.vocab_size)
        mc.vocab_size = tok.vocab_size
        tok_path = out / "tokenizer.json"
        tok.save(tok_path)

    ids = [token for text in texts for token in tok.encode(text + "\n")]
    data = torch.tensor(ids, dtype=torch.long)
    if len(data) <= mc.block_size:
        raise ValueError(
            f"Dataset has {len(data)} tokens, but block_size is {mc.block_size}; "
            "provide more text or reduce block_size."
        )

    val_fraction = tc.get("val_fraction", 0.1)
    if not 0 <= val_fraction < 1:
        raise ValueError("training.val_fraction must be in the range [0, 1).")
    split = max(mc.block_size + 1, int(len(data) * (1 - val_fraction)))
    split = min(split, len(data))
    train_data = data[:split]
    val_data = data[split:] if len(data) - split > mc.block_size else train_data

    model = GPT(mc).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tc["learning_rate"],
        weight_decay=tc.get("weight_decay", 0.01),
    )
    step = 0
    if resume:
        state = load_checkpoint(resume, model, optimizer, map_location=device)
        step = state["step"]

    steps_per_epoch = max(
        1, len(train_data) // (tc["batch_size"] * mc.block_size)
    )
    # Without max_steps, epochs remains the total target for this run.
    # With max_steps, the requested number of steps is added to the checkpoint step.
    limit = (
        step + max_steps
        if max_steps is not None
        else steps_per_epoch * tc.get("epochs", 1)
    )
    started = time.time()
    print(
        f"device={device} parameters={model.parameter_count():,} "
        f"vocab={mc.vocab_size} tokens={len(data)}"
    )

    while step < limit:
        model.train()
        x, y = _batch(train_data, tc["batch_size"], mc.block_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), tc.get("grad_clip", 1.0)
        )
        optimizer.step()
        step += 1
        epoch = step // steps_per_epoch

        if (
            step == 1
            or step % tc.get("eval_interval", 10) == 0
            or step == limit
        ):
            val_loss = _evaluate(
                model, val_data, tc["batch_size"], mc.block_size, device
            )
            seen = step * tc["batch_size"] * mc.block_size
            elapsed = max(time.time() - started, 1e-6)
            print(
                f"step={step}/{limit} train_loss={loss.item():.4f} "
                f"val_loss={val_loss:.4f} tokens={seen} "
                f"tok_per_sec={seen / elapsed:.1f}"
            )

        if step % tc.get("save_interval", 20) == 0 or step == limit:
            checkpoint_path = out / "latest.pt"
            # Store a path relative to the checkpoint, so the run directory can move.
            tokenizer_ref = os.path.relpath(
                tok_path.resolve(), start=checkpoint_path.resolve().parent
            )
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                step,
                epoch,
                mc.to_dict(),
                tokenizer_ref,
            )

    return model, tok
