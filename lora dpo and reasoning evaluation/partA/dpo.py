"""
A4 — DPO written from scratch (no TRL / no ready-made trainer).

DPO loss for one pair (x, y_w = chosen, y_l = rejected):

    L = -log sigmoid( beta * [ (log pi(y_w|x) - log ref(y_w|x))
                              - (log pi(y_l|x) - log ref(y_l|x)) ] )

    log pi(y|x)   sum of the policy's token log-probs over the REPLY tokens
                  only (rationale, <ans>, answer, <eos>); the prompt is
                  context, exactly like the SFT loss mask
    ref           a frozen copy of the starting model
    margin        the bracket above = chosen log-ratio minus rejected
                  log-ratio; this is what the brief asks to plot

Policy and reference both start as the best LoRA model (best rank from A2).
Only the policy's adapter tensors (LoRA A/B + the <sep>/<ans> row delta)
are trained; the reference never changes.

Step 0: the policy IS the reference, so every log-ratio is 0, the margin
is 0, and L = -log sigmoid(0) = log 2 = 0.6931 for any beta. Dropout is
switched off in both models (eval mode) so that this holds exactly and the
two forward passes are deterministic.

Run:  python partA/dpo.py              (beta = 0.1 and beta = 1.0)
"""

import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from lora import ALPHA_DEFAULT, load_lora_model, lora_parameters, lora_state_dict
from shared import (CKPT_DIR, DATA_DIR, FIG_DIR, OUT_DIR, evaluate_test_sets,
                    get_device, load_sp, load_test_sets, save_json)

from common.synth.encode import SpecialIds
from common.utils.seed import set_seed

BATCH = 32
EPOCHS = 2
LR = 3e-4
SEED = 42


def encode_pairs(pairs, sp):
    """Token ids for prompt+chosen and prompt+rejected, with the reply start."""
    ids = SpecialIds(sp)

    def rep(rationale, answer):
        return (sp.encode(rationale, out_type=int) + [ids.ans]
                + sp.encode(answer, out_type=int) + [ids.eos])

    out = []
    for p in pairs:
        prompt = [ids.bos] + sp.encode(p["prompt"], out_type=int) + [ids.sep]
        out.append((prompt,
                    rep(p["chosen_rationale"], p["chosen_answer"]),
                    rep(p["rejected_rationale"], p["rejected_answer"])))
    return out, ids.pad


def batch_tensors(items, pad_id, device):
    """
    Right-padded inputs and a mask marking which target positions are reply
    tokens. Right padding is safe: attention is causal, so real tokens never
    see the pads after them, and pad positions are masked out of the sum.
    """
    seqs = [p + r for p, r in items]
    T = max(len(s) for s in seqs)
    x = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T - 1))
    for i, ((p, r), s) in enumerate(zip(items, seqs)):
        x[i, :len(s)] = torch.tensor(s)
        # target position t predicts token t+1; reply tokens are s[len(p):]
        mask[i, len(p) - 1:len(s) - 1] = 1.0
    return x.to(device), mask.to(device)


def sequence_logprob(model, x, mask):
    """Sum over reply tokens of log p(token | everything before it)."""
    with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
        logits, _ = model(x[:, :-1])
    logp = F.log_softmax(logits.float(), dim=-1)
    tok = logp.gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1)
    return (tok * mask).sum(-1)


def dpo_loss(pi_c, pi_r, ref_c, ref_r, beta):
    """Returns (loss, margin per example). margin = chosen minus rejected log-ratio."""
    margin = (pi_c - ref_c) - (pi_r - ref_r)
    loss = -F.logsigmoid(beta * margin).mean()
    return loss, margin


def run(beta, rank, enc, pad_id, device):
    set_seed(SEED)
    lora_path = os.path.join(CKPT_DIR, f"lora_r{rank}.pt")
    policy = load_lora_model(lora_path, device, rank, ALPHA_DEFAULT)
    ref = load_lora_model(lora_path, device, rank, ALPHA_DEFAULT)
    for p in ref.parameters():
        p.requires_grad_(False)
    params = lora_parameters(policy)
    for p in params:
        p.requires_grad_(True)
    policy.eval(); ref.eval()                     # dropout off in both
    opt = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.95), weight_decay=0.0)

    rng = np.random.default_rng(SEED)
    steps_per_epoch = len(enc) // BATCH
    total = steps_per_epoch * EPOCHS
    log = {"beta": beta, "rank": rank, "lr": LR, "steps": total, "history": []}
    step = 0
    for epoch in range(EPOCHS):
        perm = rng.permutation(len(enc))
        for i in range(steps_per_epoch):
            idx = perm[i * BATCH:(i + 1) * BATCH]
            chosen = [(enc[j][0], enc[j][1]) for j in idx]
            rejected = [(enc[j][0], enc[j][2]) for j in idx]
            xc, mc = batch_tensors(chosen, pad_id, device)
            xr, mr = batch_tensors(rejected, pad_id, device)

            pi_c = sequence_logprob(policy, xc, mc)
            pi_r = sequence_logprob(policy, xr, mr)
            with torch.no_grad():
                ref_c = sequence_logprob(ref, xc, mc)
                ref_r = sequence_logprob(ref, xr, mr)
            loss, margin = dpo_loss(pi_c, pi_r, ref_c, ref_r, beta)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            log["history"].append({
                "step": step, "loss": loss.item(),
                "margin": margin.mean().item(),
                "chosen_logratio": (pi_c - ref_c).mean().item(),
                "rejected_logratio": (pi_r - ref_r).mean().item(),
                "pref_acc": (margin > 0).float().mean().item(),
            })
            if step == 0:
                log["step0_loss"] = loss.item()
                log["step0_margin"] = margin.mean().item()
                print(f"[beta={beta}] step 0 loss {loss.item():.6f} "
                      f"(log 2 = {math.log(2):.6f}), margin {margin.mean().item():.2e}")
            if step % 20 == 0:
                h = log["history"][-1]
                print(f"[beta={beta}] step {step}: loss {h['loss']:.4f} margin {h['margin']:.3f} "
                      f"chosen {h['chosen_logratio']:.3f} rejected {h['rejected_logratio']:.3f}")
            step += 1

    torch.save(lora_state_dict(policy), os.path.join(CKPT_DIR, f"dpo_beta{beta}.pt"))
    return policy.eval(), log


def plot(logs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def smooth(v, k=5):
        return np.convolve(v, np.ones(k) / k, mode="valid")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (beta, log), c in zip(logs.items(), ("#2a6fb0", "#d0632a")):
        steps = [h["step"] for h in log["history"]]
        m = [h["margin"] for h in log["history"]]
        axes[0].plot(steps, m, color=c, alpha=0.25, linewidth=1)
        axes[0].plot(steps[4:], smooth(m), color=c, linewidth=2, label=f"β = {beta}")
        axes[1].plot(steps, [h["loss"] for h in log["history"]], color=c, label=f"β = {beta}")
    axes[0].set_title("Mean chosen − rejected log-ratio margin")
    axes[0].set_xlabel("DPO step"); axes[0].set_ylabel("margin (nats)")
    axes[1].axhline(math.log(2), color="grey", linestyle="--", linewidth=1, label="log 2")
    axes[1].set_title("DPO loss"); axes[1].set_xlabel("DPO step"); axes[1].set_ylabel("loss")
    for a in axes:
        a.grid(alpha=0.3); a.legend()
    fig.suptitle("Sindhi Model L — DPO from the best LoRA model")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--betas", type=float, nargs="+", default=[0.1, 1.0])
    args = ap.parse_args()

    device = get_device()
    sp = load_sp()
    sweep = json.load(open(os.path.join(OUT_DIR, "a2_rank_sweep.json"), encoding="utf-8"))
    rank = sweep["best_rank"]
    pairs = [json.loads(l) for l in open(os.path.join(DATA_DIR, "pref_pairs.jsonl"), encoding="utf-8")]
    enc, pad_id = encode_pairs(pairs, sp)
    tests = load_test_sets()
    print(f"best LoRA rank from A2: r={rank}; {len(pairs)} preference pairs")

    logs, results = {}, {"rank": rank}
    for beta in args.betas:
        policy, log = run(beta, rank, enc, pad_id, device)
        log["test"] = evaluate_test_sets(policy, sp, device, tests)
        print(f"[beta={beta}] test:", {k: v["accuracy"] for k, v in log["test"].items()})
        logs[beta] = log
        results[f"beta_{beta}"] = log
        save_json(results, os.path.join(OUT_DIR, "a4_dpo.json"))
    plot(logs, os.path.join(FIG_DIR, "a4_dpo_margin.png"))


if __name__ == "__main__":
    main()
