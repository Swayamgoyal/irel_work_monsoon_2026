"""
A2 — LoRA rank sweep (r = 1, 4, 16) + memory comparison with full finetuning.

Recipe = the Phase 3 full-finetune recipe, so the only thing that changes is
WHAT is trained:
    data      Phase 3 train split (30,000 examples), same <bos>/<sep>/<ans>
              format, same prompt masking (loss only on rationale + answer)
    schedule  batch 32, 3 epochs = 2,811 steps, 3% linear warmup, cosine decay
              to 10% of peak, AdamW betas (0.9, 0.95), grad clip 1.0, seed 42
    selection val free-generation accuracy (500 val examples) after each
              epoch; keep the best epoch's adapters

Differences from full finetuning, and why:
    trainable  only LoRA A, B in the 24 FFN projections; everything else frozen
    peak LR    1e-3 instead of 3e-5. Only a tiny low-rank update is learned,
               and B starts at 0, so it needs a much larger step size to move
               in the same number of steps (picked with --lr_probe on val)
    wd         0 on A/B (standard for LoRA; the update is already tiny)
    alpha      fixed at 16 for every rank (see viva notes: with alpha/r
               scaling, the size of the update does not depend on r, so
               the same LR works for all three ranks)

Memory: peak GPU memory (torch.cuda.max_memory_allocated) over the same
training steps for full FT and for each LoRA rank, plus the Adam optimizer
state counted exactly from the optimizer's own tensors.

Run:
    python partA/train_lora.py --lr_probe       # optional: LR choice on val
    python partA/train_lora.py                  # r = 1, 4, 16 + memory
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from lora import apply_lora, count_params, lora_parameters, lora_state_dict
from shared import (CKPT_DIR, OUT_DIR, PRETRAINED_CKPT, evaluate_test_sets,
                    get_device, load_model, load_sp, load_split, load_test_sets,
                    save_json)

from common.eval.reasoning import generation_accuracy
from common.synth.encode import encode_dataset
from common.utils.seed import set_seed

ALPHA = 16
BATCH = 32
EPOCHS = 3
MAX_LEN = 128
SEED = 42
VAL_N = 500


def lr_at(step, total, peak, warmup):
    """Linear warmup, then cosine decay from peak to peak/10."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak / 10 + 0.5 * (peak - peak / 10) * (1 + math.cos(math.pi * progress))


def optimizer_state_bytes(opt) -> int:
    """Bytes held by the optimizer's own state tensors (Adam: exp_avg + exp_avg_sq)."""
    total = 0
    for st in opt.state.values():
        for v in st.values():
            if torch.is_tensor(v):
                total += v.numel() * v.element_size()
    return total


def train(rank, peak_lr, Xtr, Ytr, val_ex, sp, device, epochs=EPOCHS, tag=None,
          full_finetune=False, max_steps=None, log_every=50, token_ids=(4, 6)):
    """
    One training run. rank=None with full_finetune=True trains every weight
    (used only for the memory comparison). Returns (model, log dict).
    """
    set_seed(SEED)
    model = load_model(PRETRAINED_CKPT, device)
    if full_finetune:
        params = [p for p in model.parameters()]
        wd = 0.1
    else:
        apply_lora(model, rank, ALPHA, token_ids)
        params = lora_parameters(model)
        wd = 0.0
    opt = torch.optim.AdamW(params, lr=peak_lr, betas=(0.9, 0.95), weight_decay=wd)

    steps_per_epoch = len(Xtr) // BATCH
    total = steps_per_epoch * epochs
    warmup = max(20, int(0.03 * total))
    if max_steps:
        total = min(total, max_steps)
    rng = np.random.default_rng(SEED)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    log = {"rank": rank, "peak_lr": peak_lr, "steps": total, "train_loss": [],
           "val_acc": [], **count_params(model)}
    best_acc, best_state = -1.0, None
    model.train()
    t0 = time.time()
    for step in range(total):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps_per_epoch * epochs, peak_lr, warmup)
        i = step % steps_per_epoch
        if i == 0:
            perm = rng.permutation(len(Xtr))
        idx = perm[i * BATCH:(i + 1) * BATCH]
        x = torch.from_numpy(Xtr[idx].astype(np.int64)).to(device)
        y = torch.from_numpy(Ytr[idx].astype(np.int64)).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % log_every == 0:
            log["train_loss"].append((step, round(loss.item(), 4)))

        end_of_epoch = (step + 1) % steps_per_epoch == 0
        if end_of_epoch and not max_steps:
            acc = generation_accuracy(model, val_ex, sp, device, max_examples=VAL_N)["accuracy"]
            model.train()
            log["val_acc"].append((step + 1, acc))
            print(f"  [{tag}] epoch {(step + 1) // steps_per_epoch}: "
                  f"loss {loss.item():.4f}  val acc {acc:.4f}")
            if acc > best_acc:
                best_acc, best_state = acc, lora_state_dict(model)

    log["seconds"] = round(time.time() - t0, 1)
    if device.type == "cuda":
        log["peak_gpu_mem_MB"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    log["optimizer_state_MB"] = round(optimizer_state_bytes(opt) / 2**20, 3)
    log["grad_MB"] = round(sum(p.numel() * 4 for p in params) / 2**20, 3)

    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
        log["best_val_acc"] = best_acc
    return model.eval(), log, best_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr_probe", action="store_true",
                    help="1-epoch runs at r=4 for several LRs, scored on val only")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--strict_ffn", action="store_true",
                    help="ablation: LoRA on the FFN only, <sep>/<ans> rows stay frozen")
    args = ap.parse_args()

    device = get_device()
    sp = load_sp()
    Xtr, Ytr = encode_dataset(load_split("train"), sp, MAX_LEN)
    val_ex = load_split("val")
    os.makedirs(CKPT_DIR, exist_ok=True)

    if args.lr_probe:
        probe = {}
        for lr in (3e-4, 1e-3, 3e-3):
            _, log, _ = train(4, lr, Xtr, Ytr, val_ex, sp, device, epochs=1, tag=f"lr={lr}",
                              token_ids=() if args.strict_ffn else (4, 6))
            probe[lr] = log["val_acc"][-1][1]
        print("LR probe (r=4, 1 epoch, val acc):", probe)
        save_json(probe, os.path.join(OUT_DIR, "a2_lr_probe" + ("_strict" if args.strict_ffn else "") + ".json"))
        return

    tests = load_test_sets()
    tok = () if args.strict_ffn else (4, 6)
    suffix = "_strict_ffn" if args.strict_ffn else ""
    out_path = os.path.join(OUT_DIR, f"a2_rank_sweep{suffix}.json")
    results = {"token_rows_trainable": bool(tok)}

    # Memory reference: full finetuning over the same batches (100 steps is
    # enough: peak memory is reached on the first optimizer step).
    _, full_log, _ = train(None, 3e-5, Xtr, Ytr, val_ex, sp, device,
                           full_finetune=True, max_steps=100, tag="full")
    results["full_finetune_memory"] = {k: full_log[k] for k in
                                       ("trainable", "peak_gpu_mem_MB",
                                        "optimizer_state_MB", "grad_MB")}
    print("full FT memory:", results["full_finetune_memory"])

    for r in args.ranks:
        model, log, state = train(r, args.lr, Xtr, Ytr, val_ex, sp, device, tag=f"r={r}{suffix}",
                                  token_ids=tok)
        torch.save(state, os.path.join(CKPT_DIR, f"lora_r{r}{suffix}.pt"))
        log["test"] = evaluate_test_sets(model, sp, device, tests)
        results[f"lora_r{r}"] = log
        print(f"r={r}:", {k: v["accuracy"] for k, v in log["test"].items()},
              f"peak mem {log['peak_gpu_mem_MB']} MB, {log['seconds']} s")
        save_json(results, out_path)

    # Best rank = highest mean val accuracy (chosen on val, never on test).
    best = max(args.ranks, key=lambda r: results[f"lora_r{r}"]["best_val_acc"])
    results["best_rank"] = best
    save_json(results, out_path)
    print("best rank on val:", best)


if __name__ == "__main__":
    main()
