import math

import torch


@torch.no_grad()
def generate(
    model,
    tokenizer,
    prompt="",
    max_new_tokens=100,
    temperature=0.8,
    top_k=40,
    top_p=0.9,
):
    if (
        isinstance(max_new_tokens, bool)
        or not isinstance(max_new_tokens, int)
        or max_new_tokens < 0
    ):
        raise ValueError("max_new_tokens must be a non-negative integer.")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a finite positive number.")
    if top_k is not None and (
        isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0
    ):
        raise ValueError("top_k must be a non-negative integer or None.")
    if top_p is not None and (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or not 0 <= top_p <= 1
    ):
        raise ValueError("top_p must be between 0 and 1, or None.")

    device = next(model.parameters()).device
    token_ids = tokenizer.encode(prompt) or [32]
    output = torch.tensor([token_ids], dtype=torch.long, device=device)

    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            logits, _ = model(output[:, -model.config.block_size:])
            logits = logits[:, -1, :] / temperature

            if top_k:
                k = min(top_k, logits.size(-1))
                cutoff = torch.topk(logits, k).values[:, -1, None]
                logits = logits.masked_fill(logits < cutoff, float("-inf"))

            if top_p is not None and 0 < top_p < 1:
                sorted_logits, indices = torch.sort(logits, descending=True)
                probabilities = torch.softmax(sorted_logits, dim=-1)
                remove = probabilities.cumsum(-1) - probabilities >= top_p
                sorted_logits[remove] = float("-inf")
                filtered = torch.full_like(logits, float("-inf"))
                filtered.scatter_(1, indices, sorted_logits)
                logits = filtered

            next_token = torch.multinomial(torch.softmax(logits, dim=-1), 1)
            output = torch.cat((output, next_token), dim=1)
    finally:
        model.train(was_training)

    return tokenizer.decode(output[0, len(token_ids):].tolist())
