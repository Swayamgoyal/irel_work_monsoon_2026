"""
A5 — drift: pretraining validation perplexity before and after adaptation.

Models scored (all on the SAME tokens):
    base            Phase 2 pretrained checkpoint
    best LoRA       best rank from A2 (adapters on the base)
    DPO beta=0.1    DPO from the best LoRA model
    DPO beta=1.0    (variant 2's beta)
    + Phase 3 full finetune, for context (not required by the brief)

Data: the Sindhi pretraining validation split (val.bin copied from Ada,
uint16 token ids). The first EVAL_TOKENS tokens are cut into
non-overlapping 256-token windows (the model's full context), and
perplexity = exp(mean next-token cross-entropy) over every position.
Deterministic: no sampling, dropout off.

Run:  python partA/drift.py
"""

import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from lora import ALPHA_DEFAULT, load_lora_model
from shared import (CKPT_DIR, FULL_FT_CKPT, OUT_DIR, PRETRAINED_CKPT,
                    PRETRAIN_VAL_BIN, get_device, load_model, save_json)

EVAL_TOKENS = 2_000_000
CTX = 256
BATCH = 32


@torch.no_grad()
def perplexity(model, data, device):
    model.eval()
    n_win = (min(len(data), EVAL_TOKENS) - 1) // CTX
    x_all = np.asarray(data[:n_win * CTX]).reshape(n_win, CTX).astype(np.int64)
    y_all = np.asarray(data[1:n_win * CTX + 1]).reshape(n_win, CTX).astype(np.int64)
    nats, count = 0.0, 0
    for i in range(0, n_win, BATCH):
        x = torch.from_numpy(x_all[i:i + BATCH]).to(device)
        y = torch.from_numpy(y_all[i:i + BATCH]).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            logits, _ = model(x)
        nats += F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                y.reshape(-1), reduction="sum").item()
        count += y.numel()
    return {"ppl": math.exp(nats / count), "ce_nats": nats / count, "tokens": count}


def main():
    device = get_device()
    data = np.memmap(PRETRAIN_VAL_BIN, dtype=np.uint16, mode="r")
    rank = json.load(open(os.path.join(OUT_DIR, "a2_rank_sweep.json")))["best_rank"]

    models = {
        "base (pretrained)": lambda: load_model(PRETRAINED_CKPT, device),
        f"best LoRA (r={rank})": lambda: load_lora_model(
            os.path.join(CKPT_DIR, f"lora_r{rank}.pt"), device, rank, ALPHA_DEFAULT),
        "DPO beta=0.1": lambda: load_lora_model(
            os.path.join(CKPT_DIR, "dpo_beta0.1.pt"), device, rank, ALPHA_DEFAULT),
        "DPO beta=1.0": lambda: load_lora_model(
            os.path.join(CKPT_DIR, "dpo_beta1.0.pt"), device, rank, ALPHA_DEFAULT),
        "Phase 3 full finetune (context)": lambda: load_model(FULL_FT_CKPT, device),
        # extra rows: does drift grow with LoRA rank?
        "LoRA r=1 (context)": lambda: load_lora_model(
            os.path.join(CKPT_DIR, "lora_r1.pt"), device, 1, ALPHA_DEFAULT),
        "LoRA r=4 (context)": lambda: load_lora_model(
            os.path.join(CKPT_DIR, "lora_r4.pt"), device, 4, ALPHA_DEFAULT),
    }
    results = {}
    for name, build in models.items():
        results[name] = perplexity(build(), data, device)
        print(f"{name:<34} ppl {results[name]['ppl']:.3f}  "
              f"(CE {results[name]['ce_nats']:.4f} nats over {results[name]['tokens']:,} tokens)")
    save_json(results, os.path.join(OUT_DIR, "a5_drift.json"))


if __name__ == "__main__":
    main()
