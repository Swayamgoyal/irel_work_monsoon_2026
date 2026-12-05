"""
Punjabi (Model H) — generation quality evaluation: greedy + temperature
{0.5, 1.0, 1.5} decoding against held-out TEST-split references, scored
with BLEU-4 / chrF++ / ROUGE-L plus Distinct-1/2 and repetition rate
(Phase 2 spec section 2.3, "Generation quality").

200 held-out documents (seeded sample, each with >= 96 SentencePiece
tokens) are used: the first 32 tokens are the prompt, the next 64 tokens
are the reference continuation. The same 200 prompts are generated under
each of the 4 decoding conditions so results are directly comparable.

Usage:
    python -m punjabi.eval.run_generation_eval
"""

import argparse
import json
import os
import random

import sentencepiece as spm
import torch

from common.eval.generate import generate_batch
from common.eval.text_metrics import compute_bleu, compute_chrf, compute_rouge_l, distinct_n, repetition_rate
from common.train.checkpoint import load_model_from_checkpoint
from common.utils.logging_setup import get_logger

logger = get_logger(__name__)

PROMPT_LEN = 32
REF_LEN = 64
N_EXAMPLES = 200
CONDITIONS = [("greedy", None), ("temp_0.5", 0.5), ("temp_1.0", 1.0), ("temp_1.5", 1.5)]


def sample_examples(test_txt_path: str, sp: "spm.SentencePieceProcessor", n: int, seed: int) -> list:
    """
    Seeded sample of `n` documents from `test_txt_path`, each encoded to at
    least `PROMPT_LEN + REF_LEN` tokens. Lines are shuffled (seeded) and
    encoded lazily, stopping as soon as `n` qualifying documents are found
    — cheaper than encoding the entire (large) test split up front.
    """
    with open(test_txt_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    rng = random.Random(seed)
    indices = list(range(len(lines)))
    rng.shuffle(indices)

    examples = []
    min_len = PROMPT_LEN + REF_LEN
    for idx in indices:
        ids = sp.encode(lines[idx], out_type=int)
        if len(ids) >= min_len:
            examples.append({
                "prompt_ids": ids[:PROMPT_LEN],
                "reference_ids": ids[PROMPT_LEN:min_len],
            })
        if len(examples) >= n:
            break
    return examples


def main():
    parser = argparse.ArgumentParser(description="Punjabi generation-quality evaluation")
    parser.add_argument("--checkpoint", type=str, default="punjabi/model/checkpoints/best.pt")
    parser.add_argument("--sp_model", type=str, default="punjabi/tokenizer/vocab/punjabi_sp_32000.model")
    parser.add_argument("--test_txt", type=str, default="punjabi/data/final/test.txt")
    parser.add_argument("--n_examples", type=int, default=N_EXAMPLES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metrics_output", type=str, default="punjabi/eval/results/generation_metrics.json")
    parser.add_argument("--samples_output", type=str, default="punjabi/eval/results/generation_samples.json")
    parser.add_argument(
        "--sub_batch_size", type=int, default=256,
        help="Sequences generated concurrently. The default (256) runs all "
             "200 evaluation prompts in one batch, which is what the Phase 2 "
             "results were produced with. It needs roughly 3GB for the "
             "(n, 96, 32000) logits alone, so lower it (e.g. 64) on a smaller "
             "GPU; the generated text is unaffected, only the batching is.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model_from_checkpoint(args.checkpoint, device)
    sp = spm.SentencePieceProcessor(model_file=args.sp_model)
    logger.info(f"[punjabi] Loaded checkpoint (step {ckpt['step']:,}) and tokenizer.")

    examples = sample_examples(args.test_txt, sp, args.n_examples, args.seed)
    logger.info(f"[punjabi] Sampled {len(examples)} held-out test examples "
                f"(prompt={PROMPT_LEN} tok, reference={REF_LEN} tok).")

    references_text = [sp.decode(ex["reference_ids"]) for ex in examples]

    metrics_by_condition = {}
    all_samples = []

    for cond_name, temperature in CONDITIONS:
        prompt_batch = [ex["prompt_ids"] for ex in examples]
        full_ids_batch = generate_batch(model, prompt_batch, REF_LEN, device,
                                        temperature=temperature,
                                        sub_batch_size=args.sub_batch_size)
        hyp_ids_list = [full_ids[PROMPT_LEN:] for full_ids in full_ids_batch]
        hyp_text_list = [sp.decode(gen_ids) for gen_ids in hyp_ids_list]

        bleu = compute_bleu(hyp_text_list, references_text)
        chrf = compute_chrf(hyp_text_list, references_text)
        rouge_l = compute_rouge_l(hyp_text_list, references_text)
        dist1 = distinct_n(hyp_ids_list, 1)
        dist2 = distinct_n(hyp_ids_list, 2)
        rep_rate = repetition_rate(hyp_ids_list, n=4)

        metrics_by_condition[cond_name] = {
            "temperature": temperature,
            "bleu4": bleu, "chrf_plus_plus": chrf, "rouge_l": rouge_l,
            "distinct_1": dist1, "distinct_2": dist2, "repetition_rate": rep_rate,
        }
        logger.info(
            f"[punjabi] {cond_name}: BLEU-4={bleu:.2f} chrF++={chrf:.2f} ROUGE-L={rouge_l:.4f} "
            f"Distinct-1={dist1:.4f} Distinct-2={dist2:.4f} rep_rate={rep_rate:.4f}"
        )

        for ex, gen_text, ref_text in zip(examples, hyp_text_list, references_text):
            all_samples.append({
                "condition": cond_name,
                "prompt": sp.decode(ex["prompt_ids"]),
                "reference": ref_text,
                "generated": gen_text,
            })

    result = {
        "language": "punjabi",
        "checkpoint_step": ckpt["step"],
        "n_examples": len(examples),
        "prompt_len": PROMPT_LEN,
        "reference_len": REF_LEN,
        "metrics_by_condition": metrics_by_condition,
    }

    os.makedirs(os.path.dirname(args.metrics_output), exist_ok=True)
    with open(args.metrics_output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(args.samples_output, "w", encoding="utf-8") as f:
        json.dump(all_samples, f, indent=2, ensure_ascii=False)
    logger.info(f"[punjabi] Saved metrics to {args.metrics_output} and samples to {args.samples_output}")


if __name__ == "__main__":
    main()
