import random
import time
from pathlib import Path

import torch

from model import GPT, GPTConfig
from tokenizer import ByteBPETokenizer
from .checkpoint import save_checkpoint, load_checkpoint, read_checkpoint


def _batch(data, batch_size, block_size, device):
    if len(data) <= block_size + 1:
        raise ValueError(
            "Not enough tokens for block_size; add more text or reduce context."
        )
    starts = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts.tolist()])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts.tolist()])
    return x.to(device), y.to(device)


@torch.no_grad()
def _evaluate(model, data, batch_size, block_size, device):
    model.eval()
    values = []
    for _ in range(4):
        x, y = _batch(data, batch_size, block_size, device)
        _, loss = model(x, y)
        values.append(loss.item())
    model.train()
    return sum(values) / len(values)


def _load_resume_tokenizer(state, output_dir):
    tokenizer_data = state.get("tokenizer")
    if tokenizer_data is not None:
        return ByteBPETokenizer.from_dict(tokenizer_data)

    # Backward compatibility for checkpoints created before format v2.
    legacy_path = state.get("tokenizer_path")
    if not legacy_path or not Path(legacy_path).is_file():
        raise ValueError(
            "This old checkpoint does not contain its tokenizer and the original "
            "tokenizer file is missing. Restore tokenizer.json beside the checkpoint."
        )
    return ByteBPETokenizer.load(legacy_path)


def _validate_resume_config(requested, saved):
    keys = ("block_size", "n_layer", "n_head", "n_embd", "dropout")
    mismatches = [
        f"{key}: requested={requested.get(key)!r}, checkpoint={saved.get(key)!r}"
        for key in keys
        if requested.get(key) != saved.get(key)
    ]
    if mismatches:
        raise ValueError(
            "Model architecture differs from the checkpoint; refusing unsafe resume. "
            + "; ".join(mismatches)
        )


def train(texts, config, output_dir="checkpoints", max_steps=None, resume=None, device=None):
    if not texts:
        raise ValueError("Dataset is empty.")
    tc = config["training"]
    requested_mc = dict(config["model"])
    random.seed(tc.get("seed", 1337))
    torch.manual_seed(tc.get("seed", 1337))
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    resume_state = read_checkpoint(resume, map_location=device) if resume else None
    if resume_state:
        saved_config = resume_state["model_config"]
        _validate_resume_config(requested_mc, saved_config)
        mc = GPTConfig(**saved_config)
        tok = _load_resume_tokenizer(resume_state, out)
        if tok.vocab_size != mc.vocab_size:
            raise ValueError(
                f"Checkpoint tokenizer has {tok.vocab_size} tokens but model expects "
                f"{mc.vocab_size}."
            )
    else:
        tok = ByteBPETokenizer.train(texts, requested_mc["vocab_size"])
        requested_mc["vocab_size"] = tok.vocab_size
        mc = GPTConfig(**requested_mc)

    # Always persist a portable tokenizer artifact for standalone chat/export.
    tok_path = out / "tokenizer.json"
    tok.save(tok_path)

    ids = [token for sample in texts for token in tok.encode(sample + "\n")]
    data = torch.tensor(ids, dtype=torch.long)
    if len(data) <= mc.block_size + 1:
        raise ValueError(
            f"Dataset produced only {len(data)} tokens; need at least "
            f"{mc.block_size + 2}. Add text or reduce block_size."
        )

    split = max(mc.block_size + 2, int(len(data) * (1 - tc.get("val_fraction", 0.1))))
    split = min(split, len(data) - 1)
    train_data = data[:split]
    val_data = data[split:] if len(data) - split > mc.block_size + 1 else train_data

    model = GPT(mc).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tc["learning_rate"],
        weight_decay=tc.get("weight_decay", 0.01),
    )
    step = 0
    if resume_state:
        state = load_checkpoint(resume, model, optimizer, map_location=device)
        step = int(state.get("step", 0))

    steps_per_epoch = max(
        1, len(train_data) // (tc["batch_size"] * mc.block_size)
    )
    if max_steps is not None:
        if max_steps < 1:
            raise ValueError("max_steps must be a positive integer.")
        limit = step + max_steps
    else:
        # --resume continues for the configured number of additional epochs.
        limit = step + steps_per_epoch * tc.get("epochs", 1)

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

        eval_interval = max(1, tc.get("eval_interval", 10))
        save_interval = max(1, tc.get("save_interval", 20))
        if step == 1 or step % eval_interval == 0 or step == limit:
            val = _evaluate(
                model, val_data, tc["batch_size"], mc.block_size, device
            )
            seen = step * tc["batch_size"] * mc.block_size
            elapsed = max(time.time() - started, 1e-6)
            print(
                f"step={step}/{limit} train_loss={loss.item():.4f} "
                f"val_loss={val:.4f} tokens={seen} tok_per_sec={seen / elapsed:.1f}"
            )
        if step % save_interval == 0 or step == limit:
            save_checkpoint(
                out / "latest.pt", model, optimizer, step, epoch,
                mc.to_dict(), tok
            )

    # Also write a checkpoint when resuming from a checkpoint already at a boundary.
    if not (out / "latest.pt").exists() or step == int(resume_state.get("step", -1) if resume_state else -1):
        save_checkpoint(
            out / "latest.pt", model, optimizer, step, step // steps_per_epoch,
            mc.to_dict(), tok
        )
    return model, tok
