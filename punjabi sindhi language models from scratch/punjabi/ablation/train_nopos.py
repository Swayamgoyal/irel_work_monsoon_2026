"""
BONUS ABLATION — Punjabi (Model H) pretraining with NO positional embeddings.
=============================================================================
Identical to `punjabi/train/train.py` except it defaults to
`punjabi/configs/ablation_nopos_config.yaml`, which sets
`model.use_positional_embeddings: false`. Everything else — data, tokenizer,
optimizer, schedule, seed, token budget — matches the Phase 2 run exactly, so
the comparison isolates the position signal.

Usage:
    python -m punjabi.ablation.train_nopos
    python -m punjabi.ablation.train_nopos --fresh
    python -m punjabi.ablation.train_nopos \\
        --checkpoint_dir /home2/$USER/lma_data/punjabi/ablation_nopos \\
        --log_dir /home2/$USER/lma_data/punjabi/ablation_logs \\
        --train_bin /home2/$USER/lma_data/punjabi/final/train.bin \\
        --val_bin /home2/$USER/lma_data/punjabi/final/val.bin
"""

import argparse

import yaml

from common.train.trainer import train
from common.utils.logging_setup import get_logger

logger = get_logger(__name__)

CONFIG = "punjabi/configs/ablation_nopos_config.yaml"


def main():
    parser = argparse.ArgumentParser(
        description="Pretrain the Punjabi ablation model (no positional embeddings)"
    )
    parser.add_argument("--config", type=str, default=CONFIG)
    parser.add_argument("--fresh", action="store_true",
                        help="Ignore any existing checkpoint and start from step 0.")
    parser.add_argument("--target_tokens", type=int, default=None)
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--log_dir", type=str, default=None)
    parser.add_argument("--train_bin", type=str, default=None)
    parser.add_argument("--val_bin", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.target_tokens is not None:
        config["training"]["target_tokens"] = args.target_tokens
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.checkpoint_dir:
        config["paths"]["checkpoint_dir"] = args.checkpoint_dir
    if args.log_dir:
        config["paths"]["log_dir"] = args.log_dir
    if args.train_bin:
        config["data"]["train_bin"] = args.train_bin
    if args.val_bin:
        config["data"]["val_bin"] = args.val_bin

    # Guard against silently running a non-ablated model under this entry
    # point, which would make the whole comparison meaningless.
    if config["model"].get("use_positional_embeddings", True):
        raise ValueError(
            f"{args.config} has use_positional_embeddings=true. This entry "
            "point exists to train the ABLATED model; use "
            "punjabi/train/train.py for the standard one."
        )

    logger.info(f"Loaded ablation config from {args.config} (fresh={args.fresh})")
    train(config, fresh=args.fresh)


if __name__ == "__main__":
    main()
