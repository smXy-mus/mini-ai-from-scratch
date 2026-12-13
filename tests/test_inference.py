from types import SimpleNamespace

import pytest
import torch
from torch import nn

from inference import generate


class DummyTokenizer:
    def encode(self, text):
        return [1]

    def decode(self, token_ids):
        return ",".join(str(token_id) for token_id in token_ids)


class DummyModel(nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(block_size=4)
        self.fail = fail

    def forward(self, token_ids):
        if self.fail:
            raise RuntimeError("forward failed")
        logits = torch.zeros(
            token_ids.size(0), token_ids.size(1), 8, device=token_ids.device
        )
        return logits, None


def test_generate_restores_training_mode():
    model = DummyModel().train()
    generate(model, DummyTokenizer(), max_new_tokens=2)
    assert model.training is True


def test_generate_preserves_eval_mode():
    model = DummyModel().eval()
    generate(model, DummyTokenizer(), max_new_tokens=1)
    assert model.training is False


def test_generate_restores_mode_when_forward_raises():
    model = DummyModel(fail=True).train()
    with pytest.raises(RuntimeError, match="forward failed"):
        generate(model, DummyTokenizer(), max_new_tokens=1)
    assert model.training is True


def test_generate_allows_zero_new_tokens():
    model = DummyModel().train()
    assert generate(model, DummyTokenizer(), max_new_tokens=0) == ""
    assert model.training is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_new_tokens": -1},
        {"max_new_tokens": 1.5},
        {"temperature": 0},
        {"temperature": float("nan")},
        {"temperature": float("inf")},
        {"top_k": -1},
        {"top_k": 1.5},
        {"top_p": -0.1},
        {"top_p": 1.1},
        {"top_p": float("nan")},
    ],
)
def test_generate_rejects_invalid_sampling_parameters(kwargs):
    with pytest.raises(ValueError):
        generate(DummyModel(), DummyTokenizer(), **kwargs)


@pytest.mark.parametrize("top_p", [0, 1, None])
def test_generate_accepts_disabled_top_p_values(top_p):
    generate(DummyModel(), DummyTokenizer(), max_new_tokens=1, top_p=top_p)
