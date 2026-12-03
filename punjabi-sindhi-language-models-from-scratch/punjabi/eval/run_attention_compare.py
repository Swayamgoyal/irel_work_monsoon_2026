"""
Punjabi (Model H) — Phase 3 attention comparison: pretrained vs finetuned on
comparative-reasoning prompts (spec 3.2).
=============================================================================
Usage:
    python -m punjabi.eval.run_attention_compare
    python -m punjabi.eval.run_attention_compare --finetuned_checkpoint PATH
"""

import argparse
import json
import os

import sentencepiece as spm
import torch
import yaml

from common.eval.attention_compare import (
    compare_attention,
    plot_comparison,
    select_prompts,
    summarize,
)
from common.synth.engine import read_jsonl
from common.train.checkpoint import load_model_from_checkpoint
from common.utils.device import get_device
from common.utils.logging_setup import get_logger

logger = get_logger(__name__)

CONFIG = "punjabi/configs/phase3_config.yaml"
LABEL = "Punjabi Model H"
# Windows' pan-Indic font; matplotlib's default DejaVu Sans has no Gurmukhi
# glyphs and would render the tick labels as empty boxes.
FONT = "Nirmala UI"


def main():
    parser = argparse.ArgumentParser(description="Punjabi pretrained-vs-finetuned attention")
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--pretrained_checkpoint", default=None)
    parser.add_argument("--finetuned_checkpoint", default=None)
    parser.add_argument("--figures_dir", default="report/figures/punjabi/phase3")
    parser.add_argument("--output", default="punjabi/eval/results/attention_comparison.json")
    parser.add_argument("--n_prompts", type=int, default=3)
    parser.add_argument("--font", default=FONT)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    pre_path = args.pretrained_checkpoint or config["pretrained_checkpoint"]
    fin_path = args.finetuned_checkpoint or (
        config["paths"]["checkpoint_dir"].rstrip("/") + "/best.pt"
    )

    device = get_device()
    sp = spm.SentencePieceProcessor(model_file=config["sp_model"])
    pre_model, pre_ck = load_model_from_checkpoint(pre_path, device)
    fin_model, fin_ck = load_model_from_checkpoint(fin_path, device)
    logger.info(
        f"[punjabi] pretrained step {pre_ck.get('step')}, finetuned step {fin_ck.get('step')}"
    )

    examples = read_jsonl(config["data"]["test_iid"])
    prompts = select_prompts(examples, sp, n=args.n_prompts)
    logger.info(f"[punjabi] selected {len(prompts)} prompts for attention analysis")

    comparison = compare_attention(pre_model, fin_model, prompts, device)
    early_layer, late_layer = 0, pre_model.cfg.n_layer - 1
    summary = summarize(comparison, early_layer, late_layer)

    # "▁" is SentencePiece's word-boundary marker, a block-drawing character
    # missing from most fonts; swapped for "_" purely for figure legibility.
    token_strs = [sp.id_to_piece(t).replace("▁", "_") for t in prompts[0][1]]
    figures = plot_comparison(
        comparison, token_strs, args.figures_dir, LABEL,
        early_layer, late_layer, font_name=args.font,
    )
    logger.info(f"[punjabi] wrote {len(figures)} figures to {args.figures_dir}")

    out = {
        "language": "punjabi",
        "pretrained_checkpoint": pre_path,
        "finetuned_checkpoint": fin_path,
        "pretrained_step": pre_ck.get("step"),
        "finetuned_step": fin_ck.get("step"),
        "early_layer": early_layer,
        "late_layer": late_layer,
        "prompts": [
            {"uid": ex.uid, "task": ex.task, "prompt": ex.prompt,
             "answer": ex.answer, "n_distractors": ex.meta.get("n_distractors", 0)}
            for ex, _ in prompts
        ],
        "heatmap_token_pieces": token_strs,
        "summary": summary,
        "pretrained": comparison["pretrained"],
        "finetuned": comparison["finetuned"],
        "delta": comparison["delta"],
        "figures": figures,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    logger.info(f"[punjabi] saved attention comparison to {args.output}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
