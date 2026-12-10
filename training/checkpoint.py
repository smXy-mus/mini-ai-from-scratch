from pathlib import Path
import random
import torch


CHECKPOINT_FORMAT = 2


def read_checkpoint(path, map_location="cpu"):
    """Read a checkpoint without requiring a model instance."""
    return torch.load(path, map_location=map_location, weights_only=False)


def save_checkpoint(path, model, optimizer, step, epoch, config, tokenizer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer_data = tokenizer.to_dict() if hasattr(tokenizer, "to_dict") else tokenizer
    payload = {
        "format_version": CHECKPOINT_FORMAT,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "step": int(step),
        "epoch": int(epoch),
        "model_config": dict(config),
        "tokenizer": tokenizer_data,
        "rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
    }
    if torch.cuda.is_available():
        payload["cuda_rng_state"] = torch.cuda.get_rng_state_all()

    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path, model, optimizer=None, map_location="cpu", restore_rng=False):
    state = read_checkpoint(path, map_location=map_location)
    model.load_state_dict(state["model"])
    if optimizer is not None and state.get("optimizer"):
        optimizer.load_state_dict(state["optimizer"])
    if restore_rng:
        if state.get("rng_state") is not None:
            torch.set_rng_state(state["rng_state"].cpu())
        if state.get("python_rng_state") is not None:
            random.setstate(state["python_rng_state"])
        if torch.cuda.is_available() and state.get("cuda_rng_state"):
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    return state
