"""
Punjabi (Model H) — reasoning finetuning entry point.
=============================================================================
Thin CLI over `common.train.finetune.finetune()`; the loop, checkpoint/resume
behaviour and model selection live there.

Usage:
    python -m punjabi.finetune.finetune
    python -m punjabi.finetune.finetune --fresh
    python -m punjabi.finetune.finetune --epochs 5 --peak_lr 5e-5
    python -m punjabi.finetune.finetune \\
        --pretrained_checkpoint /home2/$USER/lma_data/punjabi/checkpoints/best.pt \\
        --checkpoint_dir /home2/$USER/lma_data/punjabi/finetuned \\
        --log_dir /home2/$USER/lma_data/punjabi/finetune_logs
"""

import argparse

import yaml

from common.train.finetune import finetune
from common.utils.logging_setup import get_logger

logger = get_logger(__name__)

CONFIG = "punjabi/configs/phase3_config.yaml"


def main():
    parser = argparse.ArgumentParser(
        description="Finetune the Punjabi (Model H) model on synthetic reasoning data"
    )
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--fresh", action="store_true",
                        help="Ignore any finetuning checkpoint and restart from "
                             "the pretrained one.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--peak_lr", type=float, default=None)
    parser.add_argument("--pretrained_checkpoint", default=None)
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--log_dir", default=None)
    parser.add_argument("--train", default=None, help="Override data.train path.")
    parser.add_argument("--val", default=None, help="Override data.val path.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.epochs is not None:
        config["finetune"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["finetune"]["batch_size"] = args.batch_size
    if args.peak_lr is not None:
        config["finetune"]["peak_lr"] = args.peak_lr
    if args.pretrained_checkpoint:
        config["pretrained_checkpoint"] = args.pretrained_checkpoint
    if args.checkpoint_dir:
        config["paths"]["checkpoint_dir"] = args.checkpoint_dir
    if args.log_dir:
        config["paths"]["log_dir"] = args.log_dir
    if args.train:
        config["data"]["train"] = args.train
    if args.val:
        config["data"]["val"] = args.val

    logger.info(f"Loaded config from {args.config} (fresh={args.fresh})")
    finetune(config, fresh=args.fresh)


if __name__ == "__main__":
    main()
