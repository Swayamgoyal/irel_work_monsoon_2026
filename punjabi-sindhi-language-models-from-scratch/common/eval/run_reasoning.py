"""
Phase 3 reasoning evaluation driver: pretrained vs finetuned, on both test
splits, under both metrics.
============================================================================
Produces the central table of the Phase 3 report. For each language it
evaluates the SAME two checkpoints (Phase 2 `best.pt` and Phase 3
`best.pt`) on `test_iid` and `test_ood`, under:

  - constrained-choice ranking, identical prompt format for both models, so
    the pretrained baseline is measured fairly rather than scoring a
    meaningless 0%; and
  - free-generation exact match, the honest end-to-end metric.

Shortcut baselines (random, majority, first-mention) are copied in from
`dataset_metadata.json` so the report can state model accuracy next to what a
non-reasoning model would score on the very same examples.
"""

import json
import os
from typing import Dict, List

import sentencepiece as spm
import torch

from common.eval.reasoning import generation_accuracy, rank_accuracy
from common.synth.engine import read_jsonl
from common.train.checkpoint import load_model_from_checkpoint
from common.utils.device import get_device
from common.utils.logging_setup import get_logger

logger = get_logger(__name__)


def evaluate_language(
    config: dict,
    finetuned_checkpoint: str,
    out_path: str,
    gen_examples: int = 500,
    rank_examples: int = 0,
) -> dict:
    """
    Run the full pretrained-vs-finetuned comparison for one language.

    Args:
        config: The language's parsed `phase3_config.yaml`.
        finetuned_checkpoint: Path to the Phase 3 `best.pt`.
        out_path: Where to write the results JSON.
        gen_examples: Examples per split for free generation (slower than
            ranking, so capped by default).
        rank_examples: Examples per split for ranking; 0 means the full split.

    Returns:
        The results dict that was written.
    """
    language = config["language"]
    device = get_device()
    sp = spm.SentencePieceProcessor(model_file=config["sp_model"])

    splits = {
        "test_iid": read_jsonl(config["data"]["test_iid"]),
        "test_ood": read_jsonl(config["data"]["test_ood"]),
    }

    checkpoints = {
        "pretrained": config["pretrained_checkpoint"],
        "finetuned": finetuned_checkpoint,
    }

    results: Dict[str, dict] = {
        "language": language,
        "model_designation": config["model_designation"],
        "checkpoints": checkpoints,
        "results": {},
    }

    for model_name, ckpt_path in checkpoints.items():
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"{model_name} checkpoint not found: {ckpt_path}")
        model, ck = load_model_from_checkpoint(ckpt_path, device)
        logger.info(
            f"[{language}] loaded {model_name} from {ckpt_path} (step {ck.get('step')})"
        )
        results["results"][model_name] = {}
        for split_name, exs in splits.items():
            logger.info(f"[{language}] {model_name} / {split_name}: ranking...")
            rank = rank_accuracy(
                model, exs, sp, device,
                max_examples=rank_examples or None,
            )
            rank.pop("per_example", None)
            logger.info(
                f"[{language}] {model_name} / {split_name}: rank acc = {rank['accuracy']}"
            )

            logger.info(f"[{language}] {model_name} / {split_name}: generating...")
            gen = generation_accuracy(
                model, exs, sp, device, max_examples=gen_examples
            )
            logger.info(
                f"[{language}] {model_name} / {split_name}: gen EM = {gen['accuracy']} "
                f"(parseable {gen['parseable_rate']})"
            )
            results["results"][model_name][split_name] = {
                "constrained_rank": rank,
                "free_generation": gen,
            }
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Carry the dataset's own shortcut baselines through so the report can
    # place model accuracy beside what guessing would achieve.
    meta_path = os.path.join(os.path.dirname(config["data"]["test_iid"]),
                             "dataset_metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        results["shortcut_baselines"] = {
            k: v for k, v in meta["shortcut_baselines"].items()
            if k in ("test_iid", "test_ood")
        }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"[{language}] wrote {out_path}")
    return results
