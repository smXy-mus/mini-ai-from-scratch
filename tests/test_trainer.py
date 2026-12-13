from pathlib import Path

import pytest
import torch

from training.checkpoint import resolve_tokenizer_path
from training.trainer import _batch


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


def test_resolve_tokenizer_path_reports_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Checkpoint tokenizer not found"):
        resolve_tokenizer_path(tmp_path / "latest.pt", "missing.json")
