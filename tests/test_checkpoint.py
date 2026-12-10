from tokenizer import ByteBPETokenizer
from training.checkpoint import read_checkpoint
from training.trainer import train


def _config():
    return {
        "model": {
            "vocab_size": 300,
            "block_size": 8,
            "n_layer": 1,
            "n_head": 2,
            "n_embd": 16,
            "dropout": 0.0,
        },
        "training": {
            "epochs": 1,
            "batch_size": 2,
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "grad_clip": 1.0,
            "val_fraction": 0.1,
            "eval_interval": 1,
            "save_interval": 1,
            "seed": 7,
        },
    }


def _texts():
    return [
        f"record number {i} has unique marker {i * 17} and label {chr(65 + i % 26)}"
        for i in range(80)
    ]


def test_checkpoint_contains_tokenizer_and_can_resume(tmp_path):
    texts = _texts()
    out = tmp_path / "run"

    _, first_tokenizer = train(texts, _config(), out, max_steps=1, device="cpu")
    checkpoint = out / "latest.pt"
    first_state = read_checkpoint(checkpoint)
    assert first_state["format_version"] == 2
    assert "tokenizer" in first_state
    assert "tokenizer_path" not in first_state

    restored = ByteBPETokenizer.from_dict(first_state["tokenizer"])
    assert restored.to_dict() == first_tokenizer.to_dict()

    # Copy only the checkpoint to a different folder: resume must not depend
    # on the old machine's tokenizer.json path.
    moved = tmp_path / "moved"
    moved.mkdir()
    moved_checkpoint = moved / "latest.pt"
    moved_checkpoint.write_bytes(checkpoint.read_bytes())

    _, resumed_tokenizer = train(
        texts, _config(), moved, max_steps=1,
        resume=moved_checkpoint, device="cpu"
    )
    final_state = read_checkpoint(moved_checkpoint)
    assert final_state["step"] == 2
    assert resumed_tokenizer.to_dict() == first_tokenizer.to_dict()
    assert final_state["model_config"]["vocab_size"] == resumed_tokenizer.vocab_size


def test_resume_rejects_different_architecture(tmp_path):
    texts = _texts()
    out = tmp_path / "run"
    train(texts, _config(), out, max_steps=1, device="cpu")
    bad = _config()
    bad["model"]["n_embd"] = 32
    try:
        train(texts, bad, out, max_steps=1, resume=out / "latest.pt", device="cpu")
    except ValueError as exc:
        assert "architecture differs" in str(exc)
    else:
        raise AssertionError("Incompatible checkpoint architecture was accepted")
