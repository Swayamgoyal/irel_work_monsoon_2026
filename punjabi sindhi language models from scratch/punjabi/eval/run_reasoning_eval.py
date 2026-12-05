"""
Punjabi (Model H) — Phase 3 reasoning evaluation.
=============================================================================
Scores the Phase 2 pretrained checkpoint and the Phase 3 finetuned
checkpoint on the held-out synthetic test splits, under both constrained
ranking and free generation. See common/eval/run_reasoning.py for why both
metrics are reported.

Usage:
    python -m punjabi.eval.run_reasoning_eval
    python -m punjabi.eval.run_reasoning_eval --gen_examples 200
"""

import argparse

import yaml

from common.eval.run_reasoning import evaluate_language
from common.utils.logging_setup import get_logger

logger = get_logger(__name__)

CONFIG = "punjabi/configs/phase3_config.yaml"
OUT = "punjabi/eval/results/reasoning_metrics.json"


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Punjabi (Model H) pretrained vs finetuned on reasoning"
    )
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--finetuned_checkpoint", default=None,
                        help="Defaults to paths.checkpoint_dir/best.pt from the config.")
    parser.add_argument("--pretrained_checkpoint", default=None)
    parser.add_argument("--gen_examples", type=int, default=500,
                        help="Examples per split for free generation.")
    parser.add_argument("--rank_examples", type=int, default=0,
                        help="Examples per split for ranking; 0 = full split.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if args.pretrained_checkpoint:
        config["pretrained_checkpoint"] = args.pretrained_checkpoint

    finetuned = args.finetuned_checkpoint or (
        config["paths"]["checkpoint_dir"].rstrip("/") + "/best.pt"
    )
    evaluate_language(
        config, finetuned, args.out,
        gen_examples=args.gen_examples, rank_examples=args.rank_examples,
    )


if __name__ == "__main__":
    main()
