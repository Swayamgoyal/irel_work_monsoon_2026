"""
The Phase 2 pretraining loop: AdamW + warmup/cosine LR schedule, mixed
precision, periodic validation, checkpoint/resume, and throughput logging
for the deadline time-boxing decision.
=============================================================================
Auto-resume behavior: if `<checkpoint_dir>/latest.pt` exists, training
resumes from it by default (model/optimizer/schedule/step/tokens_seen all
restored) unless `fresh=True` is passed — this is a deliberate default-safe
choice so an accidental re-run of `train.py` never silently discards hours
of progress. A resumed run keeps the ORIGINAL schedule's `total_steps`
(read from the checkpoint), not a value recomputed from the current config
— if you want to change the token target, pass `fresh=True` to start a
clean run with a schedule shaped for the new target end-to-end (this is
the "restart with a corrected budget" path described in the plan for when
the initial throughput probe shows the full 500M-token target won't fit
the time budget).

Every `log_interval` steps, a line is appended to `<log_dir>/loss_log.jsonl`
including a live `projected_hours_to_target` — this is what the deadline
go/no-go decision (10h / 18h thresholds) is read from.
"""

import json
import os
import time
from typing import Optional

import torch

from common.data.loader import get_random_batch, load_memmap
from common.model.config import GPTConfig
from common.model.gpt import GPTLanguageModel
from common.train.checkpoint import (
    find_latest,
    load_checkpoint,
    prune_old_checkpoints,
    save_checkpoint,
)
from common.train.optim import build_optimizer
from common.train.schedule import ScheduleConfig, get_lr
from common.utils.device import get_device, get_precision_policy
from common.utils.logging_setup import get_logger
from common.utils.seed import set_seed

logger = get_logger(__name__)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


@torch.no_grad()
def evaluate_val_loss(model, val_data, context_length, batch_size, eval_iters, device, policy) -> float:
    """
    Cheap validation-loss estimate: average cross-entropy over `eval_iters`
    randomly sampled batches from `val_data`. Used during training for
    `best.pt` selection and the loss-curve overlay — NOT the final reported
    PPL/BPB numbers, which instead use a full deterministic sequential pass
    (see common/eval/perplexity.py).
    """
    model.eval()
    total_loss = 0.0
    for _ in range(eval_iters):
        x, y = get_random_batch(val_data, context_length, batch_size, device)
        with policy.autocast_ctx():
            _, loss = model(x, y)
        total_loss += loss.item()
    model.train()
    return total_loss / eval_iters


def plot_loss_curve(log_path: str, output_path: str, language: str) -> None:
    """
    Read `loss_log.jsonl` and render a labeled train/val loss curve.
    Required to have a title, x-label, y-label, and legend per the
    project's visualization guideline (a plot missing these can score zero
    for that component).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps, train_losses = [], []
    val_steps, val_losses = [], []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            steps.append(entry["step"])
            train_losses.append(entry["train_loss"])
            if entry.get("val_loss") is not None:
                val_steps.append(entry["step"])
                val_losses.append(entry["val_loss"])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(steps, train_losses, label="Train loss", color="#3b6ea5", linewidth=1)
    if val_losses:
        ax.plot(val_steps, val_losses, label="Validation loss", color="#d9622b",
                 marker="o", markersize=4, linewidth=1.5)
    ax.set_title(f"{language.capitalize()} — Phase 2 Pretraining Loss")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Cross-entropy loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info(f"Loss curve saved to {output_path}")


def train(config: dict, fresh: bool = False) -> None:
    """
    Run (or resume) pretraining for one language, from a fully-resolved
    config dict (as loaded from `<language>/configs/phase2_config.yaml`).

    Args:
        config: Parsed YAML config with `language`, `vocab_size`, `model`,
            `data`, `training`, and `paths` sections (see
            punjabi/configs/phase2_config.yaml for the schema).
        fresh: If True, ignore any existing `latest.pt` and start a new run
            from step 0 with a schedule shaped for the current
            `target_tokens` — used when restarting with an adjusted token
            budget after the initial throughput probe (see module
            docstring).
    """
    language = config["language"]
    m = config["model"]
    d = config["data"]
    t = config["training"]
    p = config["paths"]

    set_seed(t["seed"])
    device = get_device()
    policy = get_precision_policy(device)
    logger.info(f"[{language}] device={device}, precision policy={policy.label}")

    model_cfg = GPTConfig(
        vocab_size=config["vocab_size"],
        d_model=m["d_model"], n_layer=m["n_layer"], n_head=m["n_head"],
        d_ff=m["d_ff"], context_length=m["context_length"],
        dropout=m["dropout"], bias=m.get("bias", True),
        tie_embeddings=m.get("tie_embeddings", True),
        # Defaults to True, so every Phase 2 config keeps its behaviour; only
        # the bonus ablation config sets this false.
        use_positional_embeddings=m.get("use_positional_embeddings", True),
    )
    model = GPTLanguageModel(model_cfg).to(device)
    param_count = model.count_parameters()
    logger.info(f"[{language}] model built: {param_count:,} trainable parameters (~{param_count/1e6:.2f}M)")

    optimizer = build_optimizer(
        model, weight_decay=t["weight_decay"], peak_lr=t["peak_lr"], betas=(0.9, 0.95),
    )

    checkpoint_dir = p["checkpoint_dir"]
    log_dir = p["log_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    loss_log_path = os.path.join(log_dir, "loss_log.jsonl")

    latest_path = None if fresh else find_latest(checkpoint_dir)

    if latest_path:
        logger.info(f"[{language}] Resuming from {latest_path}")
        ckpt = load_checkpoint(latest_path, device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        sched = ScheduleConfig.from_dict(ckpt["scheduler_state"])
        # ckpt["step"] is the step index that had ALREADY completed when the
        # checkpoint was written, so resume from the next one (otherwise
        # that step's update would be silently applied twice).
        start_step = ckpt["step"] + 1
        tokens_seen = ckpt["tokens_seen"]
        best_val_loss = ckpt.get("val_loss") or float("inf")
        logger.info(f"[{language}] Resumed at step {start_step:,}, tokens_seen={tokens_seen:,}")
    else:
        batch_tokens = t["batch_size"] * m["context_length"]
        total_steps = max(1, t["target_tokens"] // batch_tokens)
        warmup_steps = int(_clamp(0.02 * total_steps, 200, 1000))
        sched = ScheduleConfig(
            warmup_steps=warmup_steps, total_steps=total_steps,
            peak_lr=t["peak_lr"], min_lr=t["min_lr"],
        )
        start_step = 0
        tokens_seen = 0
        best_val_loss = float("inf")
        logger.info(
            f"[{language}] Fresh run: target_tokens={t['target_tokens']:,}, "
            f"total_steps={total_steps:,}, warmup_steps={warmup_steps:,}"
        )

    train_data = load_memmap(d["train_bin"])
    val_data = load_memmap(d["val_bin"])

    session_start_time = time.time()
    session_start_tokens = tokens_seen
    batch_tokens = t["batch_size"] * m["context_length"]

    for step in range(start_step, sched.total_steps):
        lr = get_lr(step, sched)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_random_batch(train_data, m["context_length"], t["batch_size"], device)
        with policy.autocast_ctx():
            _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        policy.backward(loss, optimizer, t["grad_clip"])
        tokens_seen += batch_tokens

        val_loss_this_step: Optional[float] = None
        if step > 0 and step % t["eval_interval"] == 0:
            val_loss_this_step = evaluate_val_loss(
                model, val_data, m["context_length"], t["batch_size"],
                t["eval_iters"], device, policy,
            )
            if val_loss_this_step < best_val_loss:
                best_val_loss = val_loss_this_step
                save_checkpoint(
                    os.path.join(checkpoint_dir, "best.pt"), model, optimizer, sched,
                    step, tokens_seen, val_loss_this_step, config,
                )
                logger.info(f"[{language}] step {step:,}: new best val_loss={val_loss_this_step:.4f} -> saved best.pt")

        if step % t["log_interval"] == 0:
            elapsed = time.time() - session_start_time
            tokens_this_session = tokens_seen - session_start_tokens
            tokens_per_sec = tokens_this_session / elapsed if elapsed > 0 else 0.0
            remaining_tokens = max(0, t["target_tokens"] - tokens_seen)
            projected_hours = (remaining_tokens / tokens_per_sec / 3600) if tokens_per_sec > 0 else float("inf")

            log_entry = {
                "step": step,
                "tokens_seen": tokens_seen,
                "train_loss": loss.item(),
                "val_loss": val_loss_this_step,
                "lr": lr,
                "tokens_per_sec": round(tokens_per_sec, 1),
                "elapsed_sec": round(elapsed, 1),
                "projected_hours_to_target": round(projected_hours, 2) if projected_hours != float("inf") else None,
            }
            with open(loss_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry) + "\n")

            logger.info(
                f"[{language}] step {step:,}/{sched.total_steps:,} | loss={loss.item():.4f} | "
                f"lr={lr:.2e} | tok/s={tokens_per_sec:,.0f} | "
                f"tokens_seen={tokens_seen:,} | "
                f"proj_hours_to_target={log_entry['projected_hours_to_target']}"
            )

        if step > 0 and step % t["checkpoint_interval"] == 0:
            save_checkpoint(
                os.path.join(checkpoint_dir, "latest.pt"), model, optimizer, sched,
                step, tokens_seen, val_loss_this_step, config,
            )
            save_checkpoint(
                os.path.join(checkpoint_dir, f"ckpt_step{step}.pt"), model, optimizer, sched,
                step, tokens_seen, val_loss_this_step, config,
            )
            prune_old_checkpoints(checkpoint_dir, keep_last=t.get("keep_last_checkpoints", 3))

    # Final checkpoint + loss curve, unconditionally, at the end of the loop.
    final_val_loss = evaluate_val_loss(
        model, val_data, m["context_length"], t["batch_size"], t["eval_iters"], device, policy,
    )
    save_checkpoint(
        os.path.join(checkpoint_dir, "latest.pt"), model, optimizer, sched,
        sched.total_steps, tokens_seen, final_val_loss, config,
    )
    if final_val_loss < best_val_loss:
        save_checkpoint(
            os.path.join(checkpoint_dir, "best.pt"), model, optimizer, sched,
            sched.total_steps, tokens_seen, final_val_loss, config,
        )
    logger.info(f"[{language}] Training complete. Final val_loss={final_val_loss:.4f}, tokens_seen={tokens_seen:,}")

    if os.path.exists(loss_log_path):
        plot_loss_curve(
            loss_log_path,
            os.path.join(log_dir, "loss_curve.png"),
            language,
        )
