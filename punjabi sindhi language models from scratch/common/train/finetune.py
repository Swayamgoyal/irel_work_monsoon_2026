"""
Phase 3 supervised finetuning: adapt a pretrained checkpoint to its own
language's synthetic reasoning data.
============================================================================
Deliberately reuses the Phase 2 machinery — `build_optimizer`, the
warmup/cosine `ScheduleConfig`, `save_checkpoint`/`find_latest`, and the
hardware-adaptive precision policy — so finetuned checkpoints are written in
exactly the same resume-capable format the spec requires for pretraining,
and an interrupted Ada job resumes the same way.

Differences from pretraining (`common/train/trainer.py`):

  - Starts from that language's pretrained `best.pt` rather than random init.
  - Epochs over a fixed, shuffled example set instead of sampling random
    windows from a memmap; every example is seen the same number of times.
  - Prompt tokens are masked out of the loss (`common/synth/encode.py`), so
    only the rationale and answer are supervised.
  - A much lower peak learning rate (3e-5 vs pretraining's 3e-4). The model
    is being adapted, not trained from scratch; a pretraining-scale LR here
    erases the language modelling the checkpoint already has.
  - Model selection is on validation *accuracy*, not loss — the task is
    scored by exact match, and lower cross-entropy on the rationale does not
    always mean more correct answers.

Both languages are finetuned completely independently: separate data,
separate tokenizer, separate weights, separate optimizer state.
"""

import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import sentencepiece as spm
import torch

from common.eval.reasoning import rank_accuracy
from common.model.config import GPTConfig
from common.model.gpt import GPTLanguageModel
from common.synth.encode import DEFAULT_MAX_LEN, encode_dataset
from common.synth.engine import read_jsonl
from common.train.checkpoint import find_latest, load_checkpoint, save_checkpoint
from common.train.optim import build_optimizer
from common.train.schedule import ScheduleConfig, get_lr
from common.utils.device import get_device, get_precision_policy
from common.utils.logging_setup import get_logger
from common.utils.seed import set_seed

logger = get_logger(__name__)


@torch.no_grad()
def evaluate_val_loss(model, X, Y, batch_size, device, policy, max_batches=50) -> float:
    """Mean masked cross-entropy over up to `max_batches` validation batches."""
    model.eval()
    total, n = 0.0, 0
    for start in range(0, min(len(X), max_batches * batch_size), batch_size):
        x = torch.from_numpy(X[start : start + batch_size].astype(np.int64)).to(device)
        y = torch.from_numpy(Y[start : start + batch_size].astype(np.int64)).to(device)
        with policy.autocast_ctx():
            _, loss = model(x, y)
        total += loss.item()
        n += 1
    model.train()
    return total / max(1, n)


def plot_finetune_curve(log_path: str, output_path: str, language: str) -> None:
    """
    Render the finetuning loss curve with validation accuracy on a second
    axis. Title, axis labels and legend are required by the project's
    visualization guideline.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps, losses = [], []
    acc_steps, accs = [], []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            steps.append(e["step"])
            losses.append(e["train_loss"])
            if e.get("val_accuracy") is not None:
                acc_steps.append(e["step"])
                accs.append(e["val_accuracy"])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(steps, losses, label="Train loss (completion only)",
            color="#3b6ea5", linewidth=1)
    ax.set_xlabel("Finetuning step")
    ax.set_ylabel("Masked cross-entropy loss")
    ax.set_title(f"{language.capitalize()} — Phase 3 Reasoning Finetuning")
    ax.grid(alpha=0.3)

    if accs:
        ax2 = ax.twinx()
        ax2.plot(acc_steps, accs, label="Validation accuracy (constrained rank)",
                 color="#d9622b", marker="o", markersize=4, linewidth=1.5)
        ax2.set_ylabel("Validation accuracy")
        ax2.set_ylim(0, 1)
        lines = ax.get_lines() + ax2.get_lines()
        ax.legend(lines, [l.get_label() for l in lines], loc="center right")
    else:
        ax.legend()

    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info(f"Finetuning curve saved to {output_path}")


def finetune(config: dict, fresh: bool = False) -> None:
    """
    Run (or resume) reasoning finetuning for one language.

    Args:
        config: Parsed `phase3_config.yaml` — see
            punjabi/configs/phase3_config.yaml for the schema.
        fresh: Ignore any existing `latest.pt` in the finetuning checkpoint
            directory and restart from the pretrained checkpoint.
    """
    language = config["language"]
    t = config["finetune"]
    p = config["paths"]
    d = config["data"]

    set_seed(t["seed"])
    device = get_device()
    policy = get_precision_policy(device)
    logger.info(f"[{language}] device={device}, precision={policy.label}")

    sp = spm.SentencePieceProcessor(model_file=config["sp_model"])
    max_len = t.get("max_len", DEFAULT_MAX_LEN)

    train_ex = read_jsonl(d["train"])
    val_ex = read_jsonl(d["val"])
    Xtr, Ytr = encode_dataset(train_ex, sp, max_len)
    Xva, Yva = encode_dataset(val_ex, sp, max_len)

    ckpt_dir = p["checkpoint_dir"]
    log_dir = p["log_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    loss_log_path = os.path.join(log_dir, "finetune_log.jsonl")

    batch_size = t["batch_size"]
    steps_per_epoch = max(1, len(Xtr) // batch_size)
    total_steps = steps_per_epoch * t["epochs"]
    warmup_steps = max(20, int(0.03 * total_steps))

    resume_path = None if fresh else find_latest(ckpt_dir)
    if resume_path:
        logger.info(f"[{language}] resuming finetuning from {resume_path}")
        ckpt = load_checkpoint(resume_path, device)
        model = GPTLanguageModel(GPTConfig.from_dict(ckpt["model_config"])).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer = build_optimizer(
            model, weight_decay=t["weight_decay"], peak_lr=t["peak_lr"], betas=(0.9, 0.95)
        )
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        sched = ScheduleConfig.from_dict(ckpt["scheduler_state"])
        start_step = ckpt["step"] + 1
        best_val_acc = ckpt.get("val_accuracy", 0.0) or 0.0
    else:
        pre = config["pretrained_checkpoint"]
        if not os.path.exists(pre):
            raise FileNotFoundError(
                f"Pretrained checkpoint not found at {pre}. Phase 3 must start "
                f"from this language's own Phase 2 best.pt — download it from "
                f"the Drive link in README.md."
            )
        logger.info(f"[{language}] starting from pretrained checkpoint {pre}")
        ckpt = load_checkpoint(pre, device)
        model = GPTLanguageModel(GPTConfig.from_dict(ckpt["model_config"])).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        logger.info(
            f"[{language}] loaded {model.count_parameters():,} parameters "
            f"(pretraining step {ckpt.get('step')}, "
            f"tokens_seen {ckpt.get('tokens_seen'):,})"
        )
        optimizer = build_optimizer(
            model, weight_decay=t["weight_decay"], peak_lr=t["peak_lr"], betas=(0.9, 0.95)
        )
        sched = ScheduleConfig(
            warmup_steps=warmup_steps, total_steps=total_steps,
            peak_lr=t["peak_lr"], min_lr=t["min_lr"],
        )
        start_step = 0
        best_val_acc = 0.0
        logger.info(
            f"[{language}] {len(Xtr):,} train examples, {t['epochs']} epochs, "
            f"{steps_per_epoch:,} steps/epoch, {total_steps:,} total steps"
        )

    model.train()
    rng = np.random.default_rng(t["seed"])
    session_start = time.time()

    for step in range(start_step, sched.total_steps):
        lr = get_lr(step, sched)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # Reshuffle at each epoch boundary so every example is seen once per
        # epoch, rather than sampling with replacement as pretraining does.
        idx_in_epoch = step % steps_per_epoch
        if idx_in_epoch == 0:
            perm = rng.permutation(len(Xtr))
        batch_idx = perm[idx_in_epoch * batch_size : (idx_in_epoch + 1) * batch_size]
        x = torch.from_numpy(Xtr[batch_idx].astype(np.int64)).to(device)
        y = torch.from_numpy(Ytr[batch_idx].astype(np.int64)).to(device)

        with policy.autocast_ctx():
            _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        policy.backward(loss, optimizer, t["grad_clip"])

        val_loss = None
        val_acc = None
        if step > 0 and step % t["eval_interval"] == 0:
            val_loss = evaluate_val_loss(model, Xva, Yva, batch_size, device, policy)
            acc = rank_accuracy(
                model, val_ex, sp, device, max_examples=t.get("val_accuracy_n", 500)
            )
            val_acc = acc["accuracy"]
            model.train()
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                save_checkpoint(
                    os.path.join(ckpt_dir, "best.pt"), model, optimizer, sched,
                    step, step * batch_size, val_loss, config,
                    extra={"val_accuracy": val_acc},
                )
                logger.info(
                    f"[{language}] step {step:,}: new best val accuracy "
                    f"{val_acc:.4f} -> saved best.pt"
                )

        if step % t["log_interval"] == 0:
            entry = {
                "step": step,
                "epoch": step // steps_per_epoch,
                "train_loss": loss.item(),
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "lr": lr,
                "elapsed_sec": round(time.time() - session_start, 1),
            }
            with open(loss_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
            logger.info(
                f"[{language}] step {step:,}/{sched.total_steps:,} "
                f"(epoch {entry['epoch']}) | loss={loss.item():.4f} | lr={lr:.2e}"
                + (f" | val_acc={val_acc:.4f}" if val_acc is not None else "")
            )

        if step > 0 and step % t["checkpoint_interval"] == 0:
            save_checkpoint(
                os.path.join(ckpt_dir, "latest.pt"), model, optimizer, sched,
                step, step * batch_size, val_loss, config,
                extra={"val_accuracy": best_val_acc},
            )

    final_loss = evaluate_val_loss(model, Xva, Yva, batch_size, device, policy)
    final = rank_accuracy(model, val_ex, sp, device,
                          max_examples=t.get("val_accuracy_n", 500))
    save_checkpoint(
        os.path.join(ckpt_dir, "latest.pt"), model, optimizer, sched,
        sched.total_steps, sched.total_steps * batch_size, final_loss, config,
        extra={"val_accuracy": final["accuracy"]},
    )
    if final["accuracy"] > best_val_acc:
        save_checkpoint(
            os.path.join(ckpt_dir, "best.pt"), model, optimizer, sched,
            sched.total_steps, sched.total_steps * batch_size, final_loss, config,
            extra={"val_accuracy": final["accuracy"]},
        )
    logger.info(
        f"[{language}] finetuning complete. final val loss={final_loss:.4f}, "
        f"val accuracy={final['accuracy']:.4f} (best {best_val_acc:.4f})"
    )

    if os.path.exists(loss_log_path):
        plot_finetune_curve(
            loss_log_path, os.path.join(log_dir, "finetune_curve.png"), language
        )
