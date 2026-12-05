"""
Report figure for A2/A5: test accuracy and pretraining-val perplexity vs LoRA
rank, with full finetuning as a reference line. Reads the saved JSON results.

Run:  python partA/make_figures.py   -> figures/a2_rank_sweep.png
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from shared import FIG_DIR, OUT_DIR

SETS = [("seen_entities", "seen entities", "#2a6fb0"),
        ("unseen_entities", "unseen entities", "#d0632a"),
        ("unseen_wording", "unseen wording", "#3b9a5a")]


def main():
    sweep = json.load(open(os.path.join(OUT_DIR, "a2_rank_sweep.json"), encoding="utf-8"))
    base = json.load(open(os.path.join(OUT_DIR, "baselines.json"), encoding="utf-8"))
    drift = json.load(open(os.path.join(OUT_DIR, "a5_drift.json"), encoding="utf-8"))
    ranks = [1, 4, 16]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for key, label, c in SETS:
        a1.plot(ranks, [sweep[f"lora_r{r}"]["test"][key]["accuracy"] for r in ranks],
                marker="o", color=c, label=f"LoRA, {label}")
        a1.axhline(base["full_finetune"][key]["accuracy"], color=c, linestyle="--",
                   linewidth=1, label=f"full FT, {label}")
    a1.set_xscale("log", base=2); a1.set_xticks(ranks); a1.set_xticklabels(ranks)
    a1.set_xlabel("LoRA rank r"); a1.set_ylabel("exact-match accuracy")
    a1.set_title("Test accuracy vs rank (dashed = Phase 3 full FT)")
    a1.set_ylim(0, 1); a1.grid(alpha=0.3); a1.legend(fontsize=7, ncol=2)

    names = {1: "LoRA r=1 (context)", 4: "LoRA r=4 (context)", 16: "best LoRA (r=16)"}
    a2.plot(ranks, [drift[names[r]]["ppl"] for r in ranks], marker="o", color="#6a4c93",
            label="LoRA")
    a2.axhline(drift["base (pretrained)"]["ppl"], color="black", linestyle=":",
               label="base model")
    a2.axhline(drift["Phase 3 full finetune (context)"]["ppl"], color="grey",
               linestyle="--", label="full FT")
    a2.set_xscale("log", base=2); a2.set_xticks(ranks); a2.set_xticklabels(ranks)
    a2.set_yscale("log")
    a2.set_xlabel("LoRA rank r"); a2.set_ylabel("pretraining-val perplexity (log)")
    a2.set_title("Drift vs rank (2M Sindhi val tokens)")
    a2.grid(alpha=0.3); a2.legend(fontsize=8)

    fig.suptitle("Sindhi Model L — LoRA on every FFN projection")
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, "a2_rank_sweep.png"), dpi=150)
    print("wrote", os.path.join(FIG_DIR, "a2_rank_sweep.png"))


if __name__ == "__main__":
    main()
