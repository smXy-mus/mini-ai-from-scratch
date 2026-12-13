import pytest
import torch

from tokenizer import ByteBPETokenizer
from training.checkpoint import resolve_tokenizer_path
from training.trainer import _batch, train

def test_batch_accepts_exact_minimum_sequence():
    data = torch.arange(5)
    x, y = _batch(data, batch_size=3, block_size=4, device="cpu")
    assert x.shape == (3, 4)
    assert y.shape == (3, 4)
    assert torch.equal(y, x + 1)


def test_batch_includes_last_valid_start(monkeypatch):
    data = torch.arange(10)
    requested = {}

    def choose_last_start(low, high, size):
        requested.update(low=low, high=high, size=size)
        return torch.full(size, 6, dtype=torch.long)

    monkeypatch.setattr(torch, "randint", choose_last_start)
    x, y = _batch(data, batch_size=2, block_size=3, device="cpu")

    assert requested == {"low": 0, "high": 7, "size": (2,)}
    assert torch.equal(x[0], torch.tensor([6, 7, 8]))
    assert torch.equal(y[0], torch.tensor([7, 8, 9]))


def test_batch_rejects_sequence_shorter_than_context():
    with pytest.raises(ValueError, match="Not enough tokens"):
        _batch(torch.arange(4), batch_size=1, block_size=4, device="cpu")


def test_resolve_tokenizer_path_relative_to_checkpoint(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    tokenizer = run_dir / "tokenizer.json"
    tokenizer.write_text("{}", encoding="utf-8")
    checkpoint = run_dir / "latest.pt"

    monkeypatch.chdir(tmp_path)
    assert resolve_tokenizer_path(checkpoint, "tokenizer.json") == tokenizer


def test_resolve_legacy_working_directory_relative_path(tmp_path, monkeypatch):
    run_dir = tmp_path / "checkpoints"
    run_dir.mkdir()
    tokenizer = run_dir / "tokenizer.json"
    tokenizer.write_text("{}", encoding="utf-8")
    checkpoint = run_dir / "latest.pt"

    monkeypatch.chdir(tmp_path)
    assert (
        resolve_tokenizer_path(checkpoint, "checkpoints/tokenizer.json")
        == tokenizer
    )


def test_resolve_tokenizer_path_does_not_fall_back_to_basename(
    tmp_path, monkeypatch
):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "tokenizer.json").write_text("wrong tokenizer", encoding="utf-8")
    checkpoint = run_dir / "latest.pt"
    unrelated_cwd = tmp_path / "unrelated"
    unrelated_cwd.mkdir()

    monkeypatch.chdir(unrelated_cwd)
    with pytest.raises(FileNotFoundError, match="Checkpoint tokenizer not found"):
        resolve_tokenizer_path(checkpoint, "missing/tokenizer.json")


def test_resolve_tokenizer_path_reports_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Checkpoint tokenizer not found"):
        resolve_tokenizer_path(tmp_path / "latest.pt", "missing.json")


def _tiny_config():
    return {
        "model": {
            "vocab_size": 260,
            "block_size": 8,
            "n_layer": 1,
            "n_head": 2,
            "n_embd": 16,
            "dropout": 0.0,
        },
        "training": {
            "batch_size": 2,
            "learning_rate": 0.001,
            "epochs": 1,
            "val_fraction": 0.2,
            "eval_interval": 1,
            "save_interval": 1,
            "seed": 7,
        },
    }


def test_resume_epochs_adds_epochs_after_checkpoint(tmp_path):
    output_dir = tmp_path / "run"
    corpus = [
        "hello there this is a small training corpus with enough repeated text",
        "the model learns byte pair token merges from repeated text and examples",
    ]
    config = _tiny_config()

    train(corpus, config, output_dir, max_steps=1)
    checkpoint_path = output_dir / "latest.pt"
    tokenizer = ByteBPETokenizer.load(output_dir / "tokenizer.json")
    token_ids = [
        token for text in corpus for token in tokenizer.encode(text + "\n")
    ]
    split = max(
        config["model"]["block_size"] + 1,
        int(len(token_ids) * (1 - config["training"]["val_fraction"])),
    )
    split = min(split, len(token_ids))
    steps_per_epoch = max(
        1,
        split
        // (
            config["training"]["batch_size"]
            * config["model"]["block_size"]
        ),
    )

    train(corpus, config, output_dir, resume=checkpoint_path)

    resumed_state = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    assert resumed_state["step"] == 1 + steps_per_epoch
