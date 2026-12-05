"""
Checkpoint save/load/resume, in the exact format the Phase 2 spec requires:
"Each checkpoint must contain model weights, optimizer state, scheduler
state, current training step, and a configuration file."
=============================================================================
Checkpointing is mandatory here for the same reason the spec gives for
Colab: training can be interrupted (SSH disconnect, SLURM wall-time limit,
laptop sleep) at any point, and a run that cannot resume loses marks.
`latest.pt` is overwritten every `checkpoint_interval` steps and is what
`find_latest`/`load_checkpoint` resume from by default; `best.pt` tracks the
lowest validation loss seen so far and is what evaluation/report-generation
should load from once training is done.
"""

import glob
import os
from datetime import datetime
from typing import Optional

import torch

from common.model.config import GPTConfig
from common.model.gpt import GPTLanguageModel
from common.train.schedule import ScheduleConfig
from common.utils.logging_setup import get_logger

logger = get_logger(__name__)


def save_checkpoint(
    path: str,
    model: GPTLanguageModel,
    optimizer: torch.optim.Optimizer,
    sched: ScheduleConfig,
    step: int,
    tokens_seen: int,
    val_loss: Optional[float],
    train_config: dict,
    extra: Optional[dict] = None,
) -> None:
    """
    Write a checkpoint containing every spec-required field.

    Args:
        path: Destination `.pt` file path.
        model: The model whose `state_dict()` is saved.
        optimizer: The optimizer whose `state_dict()` is saved.
        sched: LR schedule hyperparameters (see schedule.py — this plus
            `step` fully determines "scheduler state").
        step: Current training step.
        tokens_seen: Total tokens consumed so far.
        val_loss: Most recent validation loss, if available.
        train_config: The full resolved training config (language, data
            paths, batch size, target tokens, etc.) — kept separately from
            the model's own `GPTConfig` so both are recoverable.
        extra: Optional additional top-level fields. Phase 3 uses this to
            record `val_accuracy`, which is what finetuning selects its best
            checkpoint on (see common/train/finetune.py); Phase 2 passes
            nothing and its checkpoint layout is unchanged.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "step": step,
        "tokens_seen": tokens_seen,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state": sched.to_dict(),
        "model_config": model.cfg.to_dict(),
        "train_config": train_config,
        "val_loss": val_loss,
        "timestamp": datetime.now().isoformat(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: str, device: torch.device) -> dict:
    """
    Load a checkpoint file. Does NOT build a model/optimizer itself — the
    caller reconstructs `GPTConfig`/`GPTLanguageModel`/`ScheduleConfig` from
    the returned dict and loads the state dicts, since the caller is the
    one who knows which optimizer/model class to instantiate.

    Args:
        path: Checkpoint `.pt` file path.
        device: Device to map tensors onto when loading.

    Returns:
        The raw checkpoint dict (see `save_checkpoint`'s fields).
    """
    return torch.load(path, map_location=device, weights_only=False)


def load_model_from_checkpoint(path: str, device: torch.device) -> tuple:
    """
    Convenience helper for evaluation code: load a checkpoint and return a
    ready-to-use `GPTLanguageModel` (weights loaded, moved to `device`, in
    eval mode) alongside the raw checkpoint dict (for `step`,
    `tokens_seen`, `val_loss`, etc.).

    Args:
        path: Checkpoint `.pt` file path (typically a language's `best.pt`).
        device: Device to load the model onto.

    Returns:
        (model, checkpoint_dict).
    """
    ckpt = load_checkpoint(path, device)
    cfg = GPTConfig.from_dict(ckpt["model_config"])
    model = GPTLanguageModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def find_latest(checkpoint_dir: str) -> Optional[str]:
    """
    Return the path to `latest.pt` in `checkpoint_dir` if it exists, else
    None. Used by the trainer to decide whether to auto-resume.
    """
    latest_path = os.path.join(checkpoint_dir, "latest.pt")
    return latest_path if os.path.exists(latest_path) else None


def prune_old_checkpoints(checkpoint_dir: str, keep_last: int = 3) -> None:
    """
    Delete numbered `ckpt_step*.pt` files beyond the most recent
    `keep_last`, to bound disk usage. Never touches `latest.pt`/`best.pt`.
    """
    numbered = sorted(
        glob.glob(os.path.join(checkpoint_dir, "ckpt_step*.pt")),
        key=os.path.getmtime,
    )
    for old_path in numbered[:-keep_last] if keep_last > 0 else numbered:
        os.remove(old_path)
        logger.info(f"Pruned old checkpoint: {old_path}")
