"""
Phase 3 attention analysis: pretrained vs finetuned, on comparative-reasoning
prompts (spec 3.2).
============================================================================
Reuses the Phase 2 toolkit (`common/eval/attention_analysis.py`) unchanged —
the same entropy and mean-attention-distance definitions, the same heatmap
renderer — and simply runs it twice, once per checkpoint, on the SAME
prompts, so every difference in the output is attributable to finetuning
rather than to a different measurement.

Two departures from the Phase 2 analysis, both deliberate:

  - The inputs are reasoning prompts drawn from this language's held-out
    test split, not generic corpus sentences. The spec asks specifically
    about behaviour "on comparative-reasoning prompts", and a premise-plus-
    question prompt is where any task-specific head specialization would
    have to show up.

  - Prompts containing a DISTRACTOR premise are preferred. A distractor is
    an irrelevant comparison on another attribute, so a model that has
    learned the task should attend to the two relevant premises and not the
    third. That makes the distractor prompts the most diagnostic ones for
    "did finetuning change what attention selects?".

The reported quantity is the per-(layer, head) DELTA (finetuned minus
pretrained) alongside both absolute matrices. Deltas are what support a
claim about whether finetuning made attention more local or more long-range,
or sharpened head specialization.
"""

import os
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from common.eval.attention_analysis import (
    analyze_attention,
    plot_attention_heatmap,
    plot_layer_head_summary,
)
from common.synth.schema import Example
from common.utils.logging_setup import get_logger

logger = get_logger(__name__)


def select_prompts(
    examples: Sequence[Example],
    sp,
    n: int = 3,
    max_tokens: int = 32,
    prefer_distractors: bool = True,
) -> List[Tuple[Example, List[int]]]:
    """
    Choose short reasoning prompts for attention analysis.

    Args:
        examples: Candidate examples (typically a held-out test split).
        sp: The language's `SentencePieceProcessor`.
        n: How many prompts to select.
        max_tokens: Upper bound on prompt length — heatmap axis labels
            become unreadable much beyond this.
        prefer_distractors: Put prompts carrying a distractor premise first,
            since they are the most diagnostic (see module docstring).

    Returns:
        List of (example, token_ids), deterministic for a given input order.
    """
    scored = []
    for ex in examples:
        ids = sp.encode(ex.prompt, out_type=int)
        if len(ids) > max_tokens:
            continue
        has_distractor = bool(ex.meta.get("n_distractors", 0))
        # Sort key: distractor prompts first (when preferred), then shortest.
        rank = (0 if (has_distractor and prefer_distractors) else 1, len(ids))
        scored.append((rank, ex, ids))
    scored.sort(key=lambda t: t[0])
    return [(ex, ids) for _, ex, ids in scored[:n]]


def compare_attention(
    pretrained_model,
    finetuned_model,
    prompts: Sequence[Tuple[Example, List[int]]],
    device: torch.device,
) -> dict:
    """
    Run both checkpoints over the same prompts and collect matched
    entropy/distance matrices plus their deltas.

    Returns:
        Dict with `pretrained`/`finetuned` entropy and distance matrices,
        the elementwise deltas, and the raw first-example attention tensors
        for each model (for heatmap plotting).
    """
    id_lists = [ids for _, ids in prompts]
    pre = analyze_attention(pretrained_model, id_lists, device)
    fin = analyze_attention(finetuned_model, id_lists, device)

    def delta(a, b):
        return [
            [round(b[i][j] - a[i][j], 4) for j in range(len(a[i]))]
            for i in range(len(a))
        ]

    return {
        "pretrained": {
            "entropy_matrix": pre["entropy_matrix"],
            "distance_matrix": pre["distance_matrix"],
        },
        "finetuned": {
            "entropy_matrix": fin["entropy_matrix"],
            "distance_matrix": fin["distance_matrix"],
        },
        "delta": {
            "entropy_matrix": delta(pre["entropy_matrix"], fin["entropy_matrix"]),
            "distance_matrix": delta(pre["distance_matrix"], fin["distance_matrix"]),
        },
        "_raw": {
            "pretrained": pre["raw_attention_first_example"],
            "finetuned": fin["raw_attention_first_example"],
        },
    }


def summarize(comparison: dict, early_layer: int, late_layer: int) -> dict:
    """
    Condense the delta matrices into the few numbers the report actually
    quotes: mean entropy/distance per model, the shift after finetuning, and
    the spread between the most local and most long-range head in the early
    and late layers (the head-specialization measure used in Phase 2).
    """
    def mean(m):
        flat = [v for row in m for v in row]
        return round(sum(flat) / len(flat), 4)

    def spread(m, layer):
        row = m[layer]
        return {
            "min": round(min(row), 4),
            "max": round(max(row), 4),
            "spread": round(max(row) - min(row), 4),
            "most_local_head": int(min(range(len(row)), key=lambda h: row[h])),
            "most_distant_head": int(max(range(len(row)), key=lambda h: row[h])),
        }

    out = {}
    for name in ("pretrained", "finetuned"):
        ent = comparison[name]["entropy_matrix"]
        dist = comparison[name]["distance_matrix"]
        out[name] = {
            "mean_entropy": mean(ent),
            "mean_distance": mean(dist),
            "distance_spread_early_layer": spread(dist, early_layer),
            "distance_spread_late_layer": spread(dist, late_layer),
        }
    out["shift"] = {
        "mean_entropy": round(
            out["finetuned"]["mean_entropy"] - out["pretrained"]["mean_entropy"], 4
        ),
        "mean_distance": round(
            out["finetuned"]["mean_distance"] - out["pretrained"]["mean_distance"], 4
        ),
        "late_layer_spread": round(
            out["finetuned"]["distance_spread_late_layer"]["spread"]
            - out["pretrained"]["distance_spread_late_layer"]["spread"], 4
        ),
    }
    return out


def plot_comparison(
    comparison: dict,
    token_strs: List[str],
    figures_dir: str,
    language_label: str,
    early_layer: int,
    late_layer: int,
    heads_to_plot: int = 3,
    font_name: Optional[str] = None,
) -> List[str]:
    """
    Write matched pretrained/finetuned heatmaps for one early and one late
    layer, plus delta summary plots. Returns the paths written.
    """
    os.makedirs(figures_dir, exist_ok=True)
    written = []

    for model_name in ("pretrained", "finetuned"):
        raw = comparison["_raw"][model_name]
        for layer_idx in (early_layer, late_layer):
            attn = raw[layer_idx]
            for head_idx in range(min(heads_to_plot, attn.shape[0])):
                title = (
                    f"{language_label} — {model_name} — L{layer_idx} H{head_idx}\n"
                    f"comparative-reasoning prompt"
                )
                path = os.path.join(
                    figures_dir, f"attn_{model_name}_L{layer_idx}_H{head_idx}.png"
                )
                plot_attention_heatmap(
                    attn[head_idx].numpy(), token_strs, title, path, font_name=font_name
                )
                written.append(path)

    for key, label in (
        ("entropy_matrix", "Entropy shift (nats, finetuned - pretrained)"),
        ("distance_matrix", "Distance shift (positions, finetuned - pretrained)"),
    ):
        path = os.path.join(figures_dir, f"delta_{key.split('_')[0]}.png")
        plot_layer_head_summary(
            comparison["delta"][key],
            f"{language_label} — change in attention {key.split('_')[0]} after finetuning",
            label,
            path,
        )
        written.append(path)

    return written
