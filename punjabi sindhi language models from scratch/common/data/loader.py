"""
Memmap-backed batch sampling for training and evaluation.
=============================================================================
`.bin` files produced by `binarize.py` are opened as `np.memmap` in
read-only mode: the OS pages in only the bytes actually touched, so RAM
usage stays flat regardless of file size (this machine has limited free
RAM, which is exactly why raw-text-in-a-Python-list was ruled out).

Two access patterns are provided:
    - `get_random_batch`: samples `batch_size` random fixed-length windows
      per call — used during training, where random sampling with
      replacement across steps is standard and simplest.
    - `iter_sequential_batches`: walks the data in non-overlapping windows
      exactly once, in order — used for final PPL/BPB evaluation, where a
      reproducible, complete pass over the held-out set is required rather
      than a random sample of it.
"""

from typing import Iterator, Tuple

import numpy as np
import torch


def load_memmap(bin_path: str) -> np.memmap:
    """Open a `.bin` file (uint16 token ids) as a read-only memmap."""
    return np.memmap(bin_path, dtype=np.uint16, mode="r")


def get_random_batch(
    data: np.memmap,
    context_length: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Sample `batch_size` random contiguous windows of length
    `context_length` from `data`, each paired with its next-token targets
    (the same window shifted by one position).

    Args:
        data: Memmapped uint16 token array for one split.
        context_length: Window length (must be < len(data)).
        batch_size: Number of windows to sample.
        device: Device to move the resulting tensors to.

    Returns:
        (x, y): both shape (batch_size, context_length), dtype long. y[i]
        is x[i] shifted one position to the right, i.e. y[i, t] is the
        token that follows x[i, t] in the corpus.
    """
    max_start = len(data) - context_length - 1
    starts = np.random.randint(0, max_start, size=batch_size)
    x = torch.stack([
        torch.from_numpy(data[s:s + context_length].astype(np.int64)) for s in starts
    ])
    y = torch.stack([
        torch.from_numpy(data[s + 1:s + 1 + context_length].astype(np.int64)) for s in starts
    ])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def iter_sequential_batches(
    data: np.memmap,
    context_length: int,
    batch_size: int,
    device: torch.device,
) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Walk `data` in non-overlapping `context_length`-sized windows, in
    order, grouped into batches of up to `batch_size`. Used for final
    evaluation so the full held-out split is covered exactly once and
    results are reproducible (no randomness), unlike `get_random_batch`.

    The very last partial window (fewer than `context_length` tokens
    remaining) is dropped rather than padded, to keep the loss/PPL/BPB
    computation free of any padding-token bookkeeping.

    Args:
        data: Memmapped uint16 token array for one split.
        context_length: Window length.
        batch_size: Max windows per yielded batch (the final batch may be
            smaller).
        device: Device to move the resulting tensors to.

    Yields:
        (x, y) tensor pairs, same shapes/semantics as `get_random_batch`.
    """
    n_windows = (len(data) - 1) // context_length
    usable_len = n_windows * context_length

    # Vectorized instead of one Python-level numpy slice + astype + stack
    # per window: reshaping the whole usable range at once into
    # (n_windows, context_length) is the same non-overlapping windowing,
    # computed in one shot rather than a few hundred thousand individual
    # small operations (measured: the per-window version was still not
    # done evaluating a ~67M-token split after 15+ minutes; this is what
    # actually fixed it, not just the eval-side cross_entropy change).
    x_all = np.asarray(data[:usable_len]).reshape(n_windows, context_length).astype(np.int64)
    y_all = np.asarray(data[1:usable_len + 1]).reshape(n_windows, context_length).astype(np.int64)

    for batch_start in range(0, n_windows, batch_size):
        x = torch.from_numpy(x_all[batch_start:batch_start + batch_size])
        y = torch.from_numpy(y_all[batch_start:batch_start + batch_size])
        yield x.to(device, non_blocking=True), y.to(device, non_blocking=True)
