"""
Autoregressive text generation: greedy decoding and temperature sampling,
with the context-window truncation that learned absolute positional
embeddings require (Phase 2 spec section 2.3, "Generation quality").
=============================================================================
Because positions beyond `context_length` have no positional embedding at
all, once the running sequence (prompt + generated-so-far) exceeds
`context_length`, only the most recent `context_length` tokens are kept as
context for the next step — a direct, reportable consequence of the
positional-embedding choice made in common/model/gpt.py.
"""

from typing import List, Optional

import torch

from common.model.gpt import GPTLanguageModel
from common.utils.device import get_precision_policy
from common.utils.logging_setup import get_logger

logger = get_logger(__name__)


@torch.no_grad()
def generate(
    model: GPTLanguageModel,
    prompt_ids: List[int],
    max_new_tokens: int,
    device: torch.device,
    temperature: Optional[float] = None,
) -> List[int]:
    """
    Autoregressively extend `prompt_ids` by `max_new_tokens` tokens.

    Args:
        model: A trained `GPTLanguageModel`, already in eval mode.
        prompt_ids: Starting token ids (list of int).
        max_new_tokens: Number of new tokens to generate.
        device: Device to run inference on.
        temperature: If None, greedy decoding (argmax of the logits). If a
            float, temperature sampling: logits are divided by
            `temperature` before softmax, then a token is drawn from the
            resulting distribution (higher temperature -> flatter
            distribution -> more random; lower -> closer to greedy).

    Returns:
        The full token id sequence: `prompt_ids` followed by the
        `max_new_tokens` generated ids.
    """
    model.eval()
    context_length = model.cfg.context_length
    ids = list(prompt_ids)
    policy = get_precision_policy(device)

    for _ in range(max_new_tokens):
        # Keep only the most recent context_length tokens - the model has
        # no positional embedding for any position beyond that.
        window = ids[-context_length:]
        idx = torch.tensor([window], dtype=torch.long, device=device)

        with policy.autocast_ctx():
            logits, _ = model(idx)
        next_logits = logits[0, -1, :]  # logits for the position right after the window

        if temperature is None:
            next_id = int(torch.argmax(next_logits).item())
        else:
            probs = torch.softmax(next_logits / temperature, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())

        ids.append(next_id)

    return ids


@torch.no_grad()
def generate_batch(
    model: GPTLanguageModel,
    prompt_ids_batch: List[List[int]],
    max_new_tokens: int,
    device: torch.device,
    temperature: Optional[float] = None,
    sub_batch_size: int = 256,
) -> List[List[int]]:
    """
    Batched version of `generate()`: all prompts must be the same length
    (true here — every evaluation prompt is exactly PROMPT_LEN tokens).
    Generating one sequence at a time makes GPU kernel-launch/Python-loop
    overhead dominate for a model this small (measured ~25 min for 200
    sequences x 64 steps with the unbatched path); running the whole batch
    through the model together at each step gives the GPU enough work per
    launch to actually saturate, which is a large (order-of-magnitude)
    speedup for the same computation and the same token-by-token sampling
    semantics as `generate()`.

    Args:
        prompt_ids_batch: List of equal-length token-id prompts.
        max_new_tokens: Number of new tokens to generate for every prompt.
        sub_batch_size: Prompts are chunked into groups of at most this
            size (VRAM safety net for very large example counts); the
            default comfortably fits this project's ~25M-parameter models.

    Returns:
        List of full sequences (prompt + generated), one per input prompt,
        in the same order.
    """
    model.eval()
    context_length = model.cfg.context_length
    prompt_len = len(prompt_ids_batch[0])
    assert all(len(p) == prompt_len for p in prompt_ids_batch), (
        "generate_batch requires all prompts to be the same length"
    )
    policy = get_precision_policy(device)  # same bf16/fp16 autocast as training - halves the
                                             # (batch x seq x 32000-vocab) logits tensor's footprint

    all_results: List[List[int]] = []
    for chunk_start in range(0, len(prompt_ids_batch), sub_batch_size):
        chunk = prompt_ids_batch[chunk_start:chunk_start + sub_batch_size]
        ids = torch.tensor(chunk, dtype=torch.long, device=device)  # (B, prompt_len)

        for _ in range(max_new_tokens):
            window = ids[:, -context_length:]
            with policy.autocast_ctx():
                logits, _ = model(window)
            next_logits = logits[:, -1, :]  # (B, vocab_size)

            if temperature is None:
                next_ids = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                probs = torch.softmax(next_logits / temperature, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1)

            ids = torch.cat([ids, next_ids], dim=1)

        all_results.extend(ids.tolist())

    return all_results
