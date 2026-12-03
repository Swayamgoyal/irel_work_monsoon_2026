"""
Empirical verification of causal masking (Phase 2 spec section 2.1, stage
2): "verify empirically that the model cannot see the future — for example,
show that changing token t+1 does not change the logits at position t."
=============================================================================
`run_verification()` is the reusable check: it forwards a random sequence,
then forwards a second copy of that sequence with only the *future* tokens
(relative to a chosen split point) replaced by different random tokens, and
asserts the logits at and before the split point are identical in both
runs, while also checking (as a negative control, so the test cannot pass
vacuously) that logits strictly after the split point generally do change.

Run standalone against a fresh random-init model:
    python -m common.tests.test_causal_mask

Or import and call `run_verification(model, ...)` against a real trained
checkpoint (done once per language in the eval pipeline) so the report can
cite evidence from the actually-submitted model, not just a random-init toy.
"""

import argparse
import json
import os
from datetime import datetime
from typing import Optional

import torch

from common.model.config import GPTConfig
from common.model.gpt import GPTLanguageModel
from common.utils.logging_setup import get_logger
from common.utils.seed import set_seed

logger = get_logger(__name__)


def run_verification(
    model: GPTLanguageModel,
    device: torch.device,
    seq_len: int = 64,
    split_point: int = 32,
    seed: int = 0,
) -> dict:
    """
    Empirically verify the model's causal mask leaks no information from
    future positions into earlier ones.

    Args:
        model: A `GPTLanguageModel` (any weights — random init or trained).
        device: Device to run the check on.
        seq_len: Total sequence length to test with (must be <=
            model.cfg.context_length).
        split_point: Position index; tokens at indices >= split_point are
            considered "future" relative to positions < split_point.
        seed: RNG seed for the random input sequence, for reproducibility.

    Returns:
        A dict with the pass/fail verdict and the measured max absolute
        differences, suitable for json.dump into a results file and for
        quoting directly in the report.
    """
    assert seq_len <= model.cfg.context_length, "seq_len exceeds model's context_length"
    assert 0 < split_point < seq_len, "split_point must lie strictly inside the sequence"

    model = model.to(device)
    model.eval()  # disable dropout so the two runs are deterministic apart from the input change

    set_seed(seed)
    idx_a = torch.randint(0, model.cfg.vocab_size, (1, seq_len), device=device)

    idx_b = idx_a.clone()
    # Overwrite every "future" position with a different random token id,
    # guaranteed different from the original at that position.
    for t in range(split_point, seq_len):
        original = idx_b[0, t].item()
        new_token = original
        while new_token == original:
            new_token = torch.randint(0, model.cfg.vocab_size, (1,)).item()
        idx_b[0, t] = new_token

    with torch.no_grad():
        logits_a, _ = model(idx_a)
        logits_b, _ = model(idx_b)

    # Positive check: logits at/ before split_point must be unaffected by
    # changes to strictly-future tokens.
    past_diff = (logits_a[:, :split_point] - logits_b[:, :split_point]).abs().max().item()
    causal_mask_holds = past_diff < 1e-4  # small float tolerance, not exact equality

    # Negative control: logits AT/AFTER split_point should generally differ
    # (proves the test isn't vacuously trivial, e.g. from a bug that makes
    # both forward passes identical regardless of input).
    future_diff = (logits_a[:, split_point:] - logits_b[:, split_point:]).abs().max().item()
    negative_control_holds = future_diff > 1e-4

    result = {
        "timestamp": datetime.now().isoformat(),
        "seq_len": seq_len,
        "split_point": split_point,
        "seed": seed,
        "max_abs_diff_before_split": past_diff,
        "max_abs_diff_at_or_after_split": future_diff,
        "causal_mask_holds": causal_mask_holds,
        "negative_control_holds": negative_control_holds,
        "overall_pass": causal_mask_holds and negative_control_holds,
    }

    if result["overall_pass"]:
        logger.info(
            f"Causal mask verification PASSED: max diff before split={past_diff:.2e} "
            f"(<1e-4), max diff at/after split={future_diff:.2e} (>1e-4, confirms test is not vacuous)."
        )
    else:
        logger.error(f"Causal mask verification FAILED: {result}")

    return result


def main():
    """CLI entry point: run the check against a fresh random-init model and save the result."""
    parser = argparse.ArgumentParser(description="Empirically verify causal masking")
    parser.add_argument("--vocab_size", type=int, default=32000)
    parser.add_argument("--context_length", type=int, default=256)
    parser.add_argument("--seq_len", type=int, default=64)
    parser.add_argument("--split_point", type=int, default=32)
    parser.add_argument(
        "--output", type=str, default="common/tests/causal_mask_verification.json"
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = GPTConfig(vocab_size=args.vocab_size, context_length=args.context_length)
    model = GPTLanguageModel(cfg)

    result = run_verification(model, device, seq_len=args.seq_len, split_point=args.split_point)
    result["model_state"] = "random_init"
    result["param_count"] = model.count_parameters()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    logger.info(f"Result saved to {args.output}")

    if not result["overall_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
