"""
Learning-rate schedule: linear warmup, then cosine decay to a floor.
=============================================================================
The schedule is a pure function of `step` and a handful of scalar
hyperparameters (`warmup_steps`, `total_steps`, `peak_lr`, `min_lr`) — there
is no internal state to advance, so "scheduler state" in the checkpoint
(spec-required) is simply these four numbers plus the current step, from
which the exact LR at resume time is trivially recomputed deterministically.
This is deliberately simpler and less error-prone under resume/restart than
a stateful `torch.optim.lr_scheduler` object.
"""

import math
from dataclasses import dataclass


@dataclass
class ScheduleConfig:
    """
    The four numbers that fully determine the LR schedule at any step.

    Attributes:
        warmup_steps: Number of steps to linearly ramp LR from 0 to peak_lr.
        total_steps: Total planned training steps; the cosine decay reaches
            min_lr exactly at this step.
        peak_lr: LR at the end of warmup / start of decay.
        min_lr: LR floor the cosine decay approaches as step -> total_steps.
    """

    warmup_steps: int
    total_steps: int
    peak_lr: float
    min_lr: float

    def to_dict(self) -> dict:
        return {
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "peak_lr": self.peak_lr,
            "min_lr": self.min_lr,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ScheduleConfig":
        return cls(**d)


def get_lr(step: int, sched: ScheduleConfig) -> float:
    """
    Learning rate at a given step: linear warmup to `peak_lr` over
    `warmup_steps`, then cosine decay down to `min_lr` by `total_steps`,
    held at `min_lr` for any step beyond that.

    Args:
        step: Current training step (0-indexed).
        sched: The schedule's hyperparameters.

    Returns:
        The learning rate to use for this step.
    """
    if step < sched.warmup_steps:
        return sched.peak_lr * (step + 1) / sched.warmup_steps

    if step >= sched.total_steps:
        return sched.min_lr

    progress = (step - sched.warmup_steps) / max(1, sched.total_steps - sched.warmup_steps)
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return sched.min_lr + cosine_factor * (sched.peak_lr - sched.min_lr)
