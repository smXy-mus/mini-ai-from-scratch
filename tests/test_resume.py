import json

import torch

from training.trainer import train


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


def test_train_checkpoint_resume_keeps_tokenizer_and_advances_step(tmp_path):
    output_dir = tmp_path / "run"
    first_corpus = [
        "hello there this is a small training corpus",
        "the model learns byte pair token merges from repeated text",
    ]

    train(first_corpus, _tiny_config(), output_dir, max_steps=1)
    checkpoint_path = output_dir / "latest.pt"
    tokenizer_path = output_dir / "tokenizer.json"

    assert checkpoint_path.is_file()
    assert tokenizer_path.is_file()
    tokenizer_before = tokenizer_path.read_bytes()
    first_state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert first_state["step"] == 1

    # A changed corpus must not cause BPE to be retrained during resume:
    # token IDs in the checkpoint are tied to the original tokenizer.
    changed_corpus = [
        "completely different words and symbols",
        "resume should continue with the original byte pair vocabulary",
    ]
    train(
        changed_corpus,
        _tiny_config(),
        output_dir,
        max_steps=1,
        resume=checkpoint_path,
    )

    resumed_state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert tokenizer_path.read_bytes() == tokenizer_before
    assert resumed_state["step"] == 2
    assert resumed_state["tokenizer_path"] == first_state["tokenizer_path"]
    assert resumed_state["model_config"] == first_state["model_config"]
