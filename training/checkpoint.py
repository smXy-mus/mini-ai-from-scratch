from pathlib import Path

import torch


def resolve_tokenizer_path(checkpoint_path, tokenizer_path):
    """Resolve legacy and checkpoint-relative tokenizer paths."""
    path = Path(tokenizer_path).expanduser()
    if path.is_absolute():
        candidates = [path]
    else:
        checkpoint = Path(checkpoint_path).expanduser().resolve()
        candidates = [
            checkpoint.parent / path,
            path,
            checkpoint.parent / path.name,
        ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    checked = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        f"Checkpoint tokenizer not found: {tokenizer_path!s}. Checked: {checked}"
    )


def save_checkpoint(path, model, optimizer, step, epoch, config, tokenizer_path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "epoch": epoch,
        "model_config": config,
        "tokenizer_path": str(tokenizer_path),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    state = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(state["model"])
    if optimizer is not None and state.get("optimizer"):
        optimizer.load_state_dict(state["optimizer"])
    return state
