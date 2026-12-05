"""
BONUS ABLATION — build the standard-vs-ablated comparison table.
=============================================================================
Reads the Phase 2 evaluation outputs for the standard Punjabi model and the
matching outputs for the no-positional-embeddings model (produced by the
same three scripts via `scripts/run_ablation_eval.sh`) and emits a single
comparison JSON plus a side-by-side loss-curve figure.

Both models were trained on identical data with an identical optimizer,
schedule, seed and token budget, so every difference reported here is
attributable to the missing positional embedding table.

Usage:
    python -m punjabi.ablation.compare_ablation
"""

import argparse
import json
import os
from typing import Optional

from common.utils.logging_setup import get_logger

logger = get_logger(__name__)

RESULTS = "punjabi/eval/results"

STANDARD = {
    "intrinsic": f"{RESULTS}/intrinsic_metrics.json",
    "generation": f"{RESULTS}/generation_metrics.json",
    "attention": f"{RESULTS}/attention_summary.json",
}
ABLATED = {
    "intrinsic": f"{RESULTS}/ablation_nopos_intrinsic_metrics.json",
    "generation": f"{RESULTS}/ablation_nopos_generation_metrics.json",
    "attention": f"{RESULTS}/ablation_nopos_attention_summary.json",
}


def _load(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        logger.warning(f"missing {path}")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _mean_matrix(m) -> Optional[float]:
    """Mean over a (layer, head) matrix, for entropy/distance summaries."""
    if not m:
        return None
    flat = [v for row in m for v in row]
    return round(sum(flat) / len(flat), 4)


def build_comparison() -> dict:
    """
    Assemble the comparison dict: intrinsic, generation (all four decoding
    conditions), and attention summaries for both models, with deltas.
    """
    std = {k: _load(p) for k, p in STANDARD.items()}
    abl = {k: _load(p) for k, p in ABLATED.items()}

    out = {
        "description": (
            "Punjabi (Model H) with learned absolute positional embeddings "
            "vs the same model with that table removed. Identical data, "
            "tokenizer, optimizer, schedule, seed and ~500M-token budget; "
            "the ablated model has 25,036,160 parameters against the "
            "standard model's 25,118,080 (a difference of exactly "
            "context_length x d_model = 81,920)."
        ),
        "parameters": {"standard": 25118080, "ablated": 25036160, "delta": -81920},
    }

    # --- intrinsic -------------------------------------------------------
    if std["intrinsic"] and abl["intrinsic"]:
        s, a = std["intrinsic"], abl["intrinsic"]
        out["intrinsic"] = {
            "standard": {"ce_nats": s["avg_ce_nats"], "ppl": s["ppl"], "bpb": s["bpb"]},
            "ablated": {"ce_nats": a["avg_ce_nats"], "ppl": a["ppl"], "bpb": a["bpb"]},
            "delta": {
                "ce_nats": round(a["avg_ce_nats"] - s["avg_ce_nats"], 4),
                "ppl": round(a["ppl"] - s["ppl"], 4),
                "bpb": round(a["bpb"] - s["bpb"], 4),
                "ppl_ratio": round(a["ppl"] / s["ppl"], 4) if s["ppl"] else None,
            },
        }

    # --- generation ------------------------------------------------------
    if std["generation"] and abl["generation"]:
        sm = std["generation"]["metrics_by_condition"]
        am = abl["generation"]["metrics_by_condition"]
        gen = {}
        for cond in sm:
            if cond not in am:
                continue
            gen[cond] = {
                "standard": sm[cond],
                "ablated": am[cond],
                "delta": {
                    k: round(am[cond][k] - sm[cond][k], 4)
                    for k in sm[cond]
                    if isinstance(sm[cond].get(k), (int, float))
                    and isinstance(am[cond].get(k), (int, float))
                },
            }
        out["generation"] = gen

    # --- attention -------------------------------------------------------
    if std["attention"] and abl["attention"]:
        s, a = std["attention"], abl["attention"]
        s_ent, a_ent = _mean_matrix(s.get("entropy_matrix")), _mean_matrix(a.get("entropy_matrix"))
        s_dst, a_dst = _mean_matrix(s.get("distance_matrix")), _mean_matrix(a.get("distance_matrix"))
        out["attention"] = {
            "standard": {"mean_entropy": s_ent, "mean_distance": s_dst},
            "ablated": {"mean_entropy": a_ent, "mean_distance": a_dst},
            "delta": {
                "mean_entropy": round(a_ent - s_ent, 4) if None not in (s_ent, a_ent) else None,
                "mean_distance": round(a_dst - s_dst, 4) if None not in (s_dst, a_dst) else None,
            },
            "causal_mask_verification_ablated": a.get("causal_mask_verification"),
        }

    return out


def _read_loss_log(path: str):
    """Read a `loss_log.jsonl` into (steps, train_losses)."""
    steps, losses = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            steps.append(e["step"])
            losses.append(e["train_loss"])
    return steps, losses


def _moving_average(values, window: int = 25):
    """Simple centred moving average, used only to make the delta legible."""
    out = []
    for i in range(len(values)):
        lo = max(0, i - window // 2)
        hi = min(len(values), i + window // 2 + 1)
        out.append(sum(values[lo:hi]) / (hi - lo))
    return out


def plot_loss_curves(std_log: str, abl_log: str, output_path: str) -> None:
    """
    Two stacked panels: the overlaid training curves, and their smoothed
    difference.

    The second panel exists because the two runs are so close that the
    overlay alone reads as "identical" and hides a small but consistent gap.
    Plotting (ablated - standard) makes the sign and size of that gap
    visible, which is the actual result. Title, axis labels and legend are
    required by the project's visualization guideline.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not (os.path.exists(std_log) and os.path.exists(abl_log)):
        logger.warning(f"missing a loss log ({std_log} / {abl_log}); skipping plot")
        return

    s_steps, s_loss = _read_loss_log(std_log)
    a_steps, a_loss = _read_loss_log(abl_log)

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(8, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )

    ax.plot(s_steps, s_loss, label="Standard (with positional embeddings)",
            color="#3b6ea5", linewidth=1)
    ax.plot(a_steps, a_loss, label="Ablated (no positional embeddings)",
            color="#d9622b", linewidth=1, alpha=0.8)
    ax.set_title("Punjabi (Model H) — Pretraining Loss, With vs Without Positional Embeddings")
    ax.set_ylabel("Cross-entropy loss")
    ax.legend()
    ax.grid(alpha=0.3)

    # Both runs log at identical steps (same schedule/interval), but align on
    # the common prefix rather than assuming it.
    n = min(len(s_loss), len(a_loss))
    delta = [a_loss[i] - s_loss[i] for i in range(n)]
    ax2.axhline(0.0, color="#888888", linewidth=0.8)
    ax2.plot(s_steps[:n], _moving_average(delta), color="#7a4fa3", linewidth=1.2,
             label="Ablated - Standard (25-point moving average)")
    ax2.set_xlabel("Training step")
    ax2.set_ylabel("Loss difference")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info(f"comparison loss curve saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare the standard and no-positional-embeddings Punjabi models"
    )
    parser.add_argument("--output", default=f"{RESULTS}/ablation_nopos_comparison.json")
    parser.add_argument("--standard_log", default="punjabi/train/logs/loss_log.jsonl")
    parser.add_argument("--ablated_log", default="punjabi/ablation/logs/loss_log.jsonl")
    parser.add_argument("--figure", default="report/figures/punjabi/ablation_nopos/loss_curve_comparison.png")
    args = parser.parse_args()

    comparison = build_comparison()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)
    logger.info(f"wrote {args.output}")

    plot_loss_curves(args.standard_log, args.ablated_log, args.figure)
    print(json.dumps({k: v for k, v in comparison.items() if k != "generation"}, indent=2))


if __name__ == "__main__":
    main()
