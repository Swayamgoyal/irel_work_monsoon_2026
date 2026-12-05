"""
Punjabi (Model H) — pretraining entry point.
=============================================================================
Thin CLI wrapper around common.train.trainer.train(): loads
punjabi/configs/phase2_config.yaml, applies any CLI overrides, and runs (or
resumes) pretraining. See common/train/trainer.py for the actual loop,
checkpoint/resume behavior, and the deadline throughput-projection logging.

Usage:
    python -m punjabi.train.train
    python -m punjabi.train.train --fresh
    python -m punjabi.train.train --fresh --target_tokens 200000000
    python -m punjabi.train.train --checkpoint_dir /share1/USER/lma_data/punjabi/checkpoints \\
                                   --log_dir /share1/USER/lma_data/punjabi/logs \\
                                   --train_bin /share1/USER/lma_data/punjabi/final/train.bin \\
                                   --val_bin /share1/USER/lma_data/punjabi/final/val.bin
"""

import argparse

import yaml

from common.train.trainer import train
from common.utils.logging_setup import get_logger

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Pretrain the Punjabi (Model H) GPT model")
    parser.add_argument("--config", type=str, default="punjabi/configs/phase2_config.yaml")
    parser.add_argument("--fresh", action="store_true",
                         help="Ignore any existing checkpoint and start a new run from step 0 "
                              "(needed when restarting with an adjusted --target_tokens).")
    parser.add_argument("--target_tokens", type=int, default=None,
                         help="Override training.target_tokens from the config (used when "
                              "the deadline throughput probe shows the default target won't fit).")
    parser.add_argument("--checkpoint_dir", type=str, default=None,
                         help="Override paths.checkpoint_dir (e.g. for an Ada /share1 path).")
    parser.add_argument("--log_dir", type=str, default=None,
                         help="Override paths.log_dir (e.g. for an Ada /share1 path).")
    parser.add_argument("--train_bin", type=str, default=None, help="Override data.train_bin.")
    parser.add_argument("--val_bin", type=str, default=None, help="Override data.val_bin.")
    parser.add_argument("--batch_size", type=int, default=None,
                         help="Override training.batch_size (e.g. to fit a smaller-VRAM GPU).")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.target_tokens is not None:
        config["training"]["target_tokens"] = args.target_tokens
    if args.checkpoint_dir is not None:
        config["paths"]["checkpoint_dir"] = args.checkpoint_dir
    if args.log_dir is not None:
        config["paths"]["log_dir"] = args.log_dir
    if args.train_bin is not None:
        config["data"]["train_bin"] = args.train_bin
    if args.val_bin is not None:
        config["data"]["val_bin"] = args.val_bin
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size

    logger.info(f"Loaded config from {args.config} (fresh={args.fresh})")
    train(config, fresh=args.fresh)


if __name__ == "__main__":
    main()
