"""
Hardware-adaptive precision policy.
=============================================================================
The GPU actually used for a given run is not fixed in advance: local
development happens on an Ampere+ card (bf16-capable), while the real
pretraining runs on Ada HPC's RTX 2080 Ti nodes (Turing, compute capability
7.5 — fp16 tensor cores, but no native bf16). Rather than hardcode an
assumption, `get_precision_policy()` inspects the actual device at runtime
and picks the right mixed-precision strategy:

    - compute capability >= 8.0 (Ampere or newer): bf16 autocast, no
      GradScaler needed (bf16 has the same exponent range as fp32).
    - compute capability 7.x (Volta/Turing): fp16 autocast + GradScaler
      (fp16 needs loss scaling to avoid gradient underflow).
    - compute capability < 7.0, or CPU: plain fp32, no autocast. Training
      will be slow; a warning is logged so this is never silent.

Usage:
    from common.utils.device import get_device, get_precision_policy
    device = get_device()
    policy = get_precision_policy(device)
    with policy.autocast_ctx():
        logits, loss = model(x, y)
    policy.backward(loss, optimizer)  # handles GradScaler transparently
"""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional

import torch

from common.utils.logging_setup import get_logger

logger = get_logger(__name__)


def get_device() -> torch.device:
    """Return the CUDA device if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class PrecisionPolicy:
    """
    Bundles the autocast dtype (or None for fp32) and whether a
    `torch.amp.GradScaler` is needed, plus a human-readable label for
    logging/checkpoint metadata.

    Attributes:
        device: The `torch.device` this policy was chosen for.
        autocast_dtype: `torch.bfloat16`, `torch.float16`, or `None` (fp32,
            no autocast).
        use_scaler: Whether gradients must be scaled before `.backward()`
            (only true for fp16).
        label: Short human-readable description, e.g. "bf16 (Ampere+)".
    """

    device: torch.device
    autocast_dtype: Optional[torch.dtype]
    use_scaler: bool
    label: str

    def __post_init__(self) -> None:
        self.scaler = torch.amp.GradScaler(
            device=self.device.type, enabled=self.use_scaler
        )

    @contextmanager
    def autocast_ctx(self):
        """Context manager wrapping the forward pass in the right autocast (or a no-op for fp32)."""
        if self.autocast_dtype is None:
            yield
        else:
            with torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype):
                yield

    def backward(self, loss: torch.Tensor, optimizer: torch.optim.Optimizer, grad_clip: float) -> float:
        """
        Run backward + gradient clipping + optimizer step, handling
        GradScaler transparently when fp16 is active.

        Args:
            loss: Scalar loss tensor from the forward pass.
            optimizer: The optimizer to step.
            grad_clip: Max gradient norm for `clip_grad_norm_`.

        Returns:
            The (unscaled) gradient norm, as a Python float, for logging.
        """
        if self.use_scaler:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for group in optimizer.param_groups for p in group["params"]], grad_clip
            )
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for group in optimizer.param_groups for p in group["params"]], grad_clip
            )
            optimizer.step()
        return float(grad_norm)


def get_precision_policy(device: torch.device) -> PrecisionPolicy:
    """
    Inspect the given device's compute capability and return the
    appropriate `PrecisionPolicy`. See module docstring for the thresholds.

    Args:
        device: The `torch.device` training will run on.

    Returns:
        A `PrecisionPolicy` instance describing the chosen strategy.
    """
    if device.type != "cuda":
        logger.warning("No CUDA device found — training in fp32 on CPU. This will be very slow.")
        return PrecisionPolicy(device, autocast_dtype=None, use_scaler=False, label="fp32 (CPU)")

    major, _minor = torch.cuda.get_device_capability(device)
    name = torch.cuda.get_device_name(device)

    if major >= 8:
        logger.info(f"{name}: compute capability {major}.x >= 8.0 (Ampere+) -> using bf16 autocast.")
        return PrecisionPolicy(device, autocast_dtype=torch.bfloat16, use_scaler=False, label="bf16 (Ampere+)")
    elif major == 7:
        logger.info(f"{name}: compute capability {major}.x (Volta/Turing) -> using fp16 autocast + GradScaler.")
        return PrecisionPolicy(device, autocast_dtype=torch.float16, use_scaler=True, label="fp16+GradScaler (Turing/Volta)")
    else:
        logger.warning(
            f"{name}: compute capability {major}.x < 7.0 (pre-Volta) has poor mixed-precision "
            "support -> falling back to plain fp32. Training will be slower."
        )
        return PrecisionPolicy(device, autocast_dtype=None, use_scaler=False, label="fp32 (pre-Volta fallback)")
