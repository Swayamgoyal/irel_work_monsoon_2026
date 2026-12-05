"""
Intrinsic language-modeling evaluation: perplexity (PPL) and bits-per-byte
(BPB), computed with a full, deterministic, non-overlapping pass over a
held-out split (Phase 2 spec section 2.3).
=============================================================================
PPL = exp(cross-entropy in nats) is the standard measure, but it is only
comparable BETWEEN two models that share a tokenizer — Punjabi and Sindhi
have separate SentencePiece tokenizers with different fertility (1.2107 vs
1.1174 tokens/word), so a token-normalized loss alone isn't a fair H-vs-L
comparison. BPB instead normalizes by the number of *raw UTF-8 bytes* of
the source text (recorded once, in `bin_metadata.json`, at binarization
time) rather than by token count, which is exactly why the spec asks for
it: it puts both languages' language-modeling quality on the same footing
regardless of how differently their tokenizers happen to segment text.
"""

import json
import math
from typing import Optional

import torch
import torch.nn.functional as F

from common.data.loader import iter_sequential_batches
from common.model.gpt import GPTLanguageModel
from common.utils.device import get_precision_policy
from common.utils.logging_setup import get_logger

logger = get_logger(__name__)


@torch.no_grad()
def compute_perplexity_and_bpb(
    model: GPTLanguageModel,
    data,
    context_length: int,
    batch_size: int,
    device: torch.device,
    total_utf8_bytes: int,
    full_split_token_count: Optional[int] = None,
    max_tokens: Optional[int] = None,
) -> dict:
    """
    A deterministic, in-order pass over `data` (see
    `common/data/loader.py:iter_sequential_batches`), accumulating total
    cross-entropy to derive PPL and BPB.

    Args:
        model: A trained `GPTLanguageModel`, already in eval mode.
        data: Memmapped uint16 token array for the held-out split (from
            `common.data.loader.load_memmap`).
        context_length: Window length to evaluate with (should match the
            model's trained context_length).
        batch_size: Batch size for the sequential pass (affects speed only,
            not the result).
        device: Device to run inference on.
        total_utf8_bytes: Total UTF-8 byte count of the *source text* this
            split was binarized from (from `bin_metadata.json`).
        full_split_token_count: Total token count of the full split (from
            `bin_metadata.json`) — required whenever `max_tokens` truncates
            evaluation short of the full split, so the BPB byte-denominator
            can be prorated to match the fraction of the split actually
            evaluated (`total_utf8_bytes * evaluated/full`), rather than
            dividing a partial nats-sum by the FULL split's byte count.
        max_tokens: If set, stop after evaluating at least this many
            tokens (rounded up to the batch boundary) instead of walking
            the entire split. A held-out split can be tens of millions of
            tokens — evaluating a large-but-bounded, in-order prefix gives
            a statistically stable PPL/BPB estimate (standard practice; LM
            validation routinely uses far fewer tokens than this) without
            the wall-clock cost of an exhaustive pass.

    Returns:
        dict with `avg_ce_nats`, `ppl`, `bpb`, `total_tokens_evaluated`,
        `total_bytes_evaluated`.
    """
    model.eval()
    # Eval forward passes weren't using the same bf16/fp16 autocast policy
    # training did, so the (batch x seq x 32000-vocab) logits tensor was
    # being materialized in full fp32 - roughly double the memory and
    # bandwidth of the mixed-precision path, and a real contributor to
    # this GPU sitting at ~7.9/8.2GB during evaluation.
    policy = get_precision_policy(device)
    sum_nats = torch.zeros((), device=device)  # accumulate on-device; .item() only ONCE at the
    total_tokens = 0                            # end - calling .item() every batch forces a GPU
                                                  # sync each time, serializing what should overlap.

    for x, y in iter_sequential_batches(data, context_length, batch_size, device):
        with policy.autocast_ctx():
            logits, _ = model(x)
        # F.cross_entropy(reduction='sum') uses a fused, numerically-stable
        # kernel rather than manually materializing a full log_softmax
        # tensor over the 32k vocab and then gathering - meaningfully
        # faster and lighter on VRAM at this batch size (measured: the
        # manual log_softmax+gather version pushed this 8GB GPU to
        # 7.8GB/99-100% util and was still not done after 15+ minutes on a
        # ~67M-token split; this fix is the direct response to that).
        batch_nats = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum"
        )
        sum_nats += batch_nats
        total_tokens += y.numel()
        if max_tokens is not None and total_tokens >= max_tokens:
            break

    sum_nats = sum_nats.item()
    avg_ce_nats = sum_nats / total_tokens
    ppl = math.exp(avg_ce_nats)

    bytes_for_bpb = total_utf8_bytes
    if full_split_token_count is not None and total_tokens < full_split_token_count:
        bytes_for_bpb = total_utf8_bytes * (total_tokens / full_split_token_count)
    bpb = (sum_nats / math.log(2)) / bytes_for_bpb

    result = {
        "avg_ce_nats": avg_ce_nats,
        "ppl": ppl,
        "bpb": bpb,
        "total_tokens_evaluated": total_tokens,
        "total_bytes_evaluated": bytes_for_bpb,
        "full_split_token_count": full_split_token_count,
    }
    logger.info(f"PPL={ppl:.3f}, BPB={bpb:.4f} (over {total_tokens:,} tokens, {bytes_for_bpb:,.0f} bytes)")
    return result


def load_total_utf8_bytes(bin_metadata_path: str, split: str) -> int:
    """Read the total UTF-8 byte count for `split` from binarize.py's metadata file."""
    with open(bin_metadata_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return meta["splits"][split]["total_utf8_bytes"]


def load_split_token_count(bin_metadata_path: str, split: str) -> int:
    """Read the total token count for `split` from binarize.py's metadata file."""
    with open(bin_metadata_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return meta["splits"][split]["total_tokens"]
