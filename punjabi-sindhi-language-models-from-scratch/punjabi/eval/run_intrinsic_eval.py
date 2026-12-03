"""
Punjabi (Model H) — intrinsic evaluation: perplexity (PPL) and
bits-per-byte (BPB) on the held-out TEST split (never used for training or
for `best.pt` model selection, unlike the validation split — see
common/eval/perplexity.py for why BPB in particular makes this comparable
across Punjabi/Sindhi's different tokenizers).

Usage:
    python -m punjabi.eval.run_intrinsic_eval
"""

import argparse
import json
import os

import torch

from common.data.loader import load_memmap
from common.eval.perplexity import compute_perplexity_and_bpb, load_split_token_count, load_total_utf8_bytes
from common.train.checkpoint import load_model_from_checkpoint
from common.utils.logging_setup import get_logger

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Punjabi intrinsic (PPL/BPB) evaluation")
    parser.add_argument("--checkpoint", type=str, default="punjabi/model/checkpoints/best.pt")
    parser.add_argument("--test_bin", type=str, default="punjabi/data/final/test.bin")
    parser.add_argument("--bin_metadata", type=str, default="punjabi/data/final/bin_metadata.json")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument(
        "--max_eval_tokens", type=int, default=8_000_000,
        help="Cap evaluation to this many (in-order) tokens instead of the full split - "
             "a statistically stable PPL/BPB estimate without an exhaustive multi-million-token "
             "pass over the whole test split. Pass 0 to disable the cap.",
    )
    parser.add_argument("--output", type=str, default="punjabi/eval/results/intrinsic_metrics.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model_from_checkpoint(args.checkpoint, device)
    logger.info(f"[punjabi] Loaded checkpoint from step {ckpt['step']:,}, tokens_seen={ckpt['tokens_seen']:,}")

    data = load_memmap(args.test_bin)
    total_bytes = load_total_utf8_bytes(args.bin_metadata, "test")
    full_token_count = load_split_token_count(args.bin_metadata, "test")
    max_tokens = args.max_eval_tokens if args.max_eval_tokens > 0 else None

    result = compute_perplexity_and_bpb(
        model, data, model.cfg.context_length, args.batch_size, device, total_bytes,
        full_split_token_count=full_token_count, max_tokens=max_tokens,
    )
    result["language"] = "punjabi"
    result["checkpoint_step"] = ckpt["step"]
    result["tokens_seen_at_checkpoint"] = ckpt["tokens_seen"]

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    logger.info(f"[punjabi] Saved intrinsic metrics to {args.output}")


if __name__ == "__main__":
    main()
