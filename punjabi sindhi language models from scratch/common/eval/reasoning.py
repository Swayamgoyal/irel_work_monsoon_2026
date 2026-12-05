"""
Reasoning evaluation: constrained-choice accuracy and free-generation exact
match, for the Phase 3 synthetic test sets.
============================================================================
Two metrics, reported side by side, because either alone is misleading.

1. CONSTRAINED RANKING (`rank_accuracy`). For each example the model scores
   every candidate answer and the highest-scoring one is taken as its
   prediction. This is the metric that makes the *pretrained* baseline
   meaningful: a pretrained checkpoint has never seen the `<ans>` format and
   under free generation would emit ordinary prose, scoring a trivial 0% —
   which measures nothing about whether the ordering relation was already
   latent in it. Ranking asks the question the comparison actually cares
   about: given the premises, does the model assign more probability to the
   correct entity than to the wrong one?

   Both models are scored with the identical prefix
   `<bos> {prompt} <sep> <ans> {choice}`. The `<sep>`/`<ans>` tokens mean
   nothing to the pretrained model, but they are a *constant* prefix across
   all choices of an example, so they shift every candidate's score equally
   and leave the ranking driven by the prompt and the candidate text.

   Scores are length-normalized (mean log-probability per answer token)
   because candidate entity names differ in token count and a summed score
   would systematically favour shorter names.

2. FREE-GENERATION EXACT MATCH (`generation_accuracy`). The model continues
   from `<bos> {prompt} <sep>`, and the span after the first generated
   `<ans>` is compared to the gold answer. This is the honest end-to-end
   metric for the finetuned model — it must produce the format, a rationale,
   and the right answer unaided — and is expected to be ~0 for the
   pretrained one.

The gap between the two for the finetuned model separates "learned the
task format" from "learned the relation".
"""

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from common.synth.encode import SpecialIds, encode_prompt
from common.synth.schema import Example
from common.utils.device import get_precision_policy
from common.utils.logging_setup import get_logger

logger = get_logger(__name__)


def _pad_batch(seqs: List[List[int]], pad_id: int) -> Tuple[torch.Tensor, List[int]]:
    """
    Right-pad variable-length id lists into one (B, T) tensor.

    Right-padding is safe here even though the model has no padding mask:
    attention is causal, so a real token at position t can never attend to a
    pad token at position > t, and only logits at real positions are read.
    Left-padding would NOT be safe — hence the length-bucketing used for
    generation below.
    """
    n = max(len(s) for s in seqs)
    out = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out, [len(s) for s in seqs]


@torch.no_grad()
def rank_accuracy(
    model,
    examples: Sequence[Example],
    sp,
    device: torch.device,
    batch_size: int = 64,
    max_examples: Optional[int] = None,
) -> dict:
    """
    Constrained-choice accuracy: argmax over each example's candidate answers
    by length-normalized log-probability.

    Args:
        model: A `GPTLanguageModel` in eval mode (pretrained or finetuned).
        examples: Examples to score.
        sp: The language's `SentencePieceProcessor`.
        device: Device to run on.
        batch_size: Number of (example, choice) sequences per forward pass.
        max_examples: Optionally score only the first N examples — used for
            the cheap periodic check during finetuning.

    Returns:
        Dict with overall accuracy, per-task accuracy, and the number scored.
    """
    exs = list(examples)[: max_examples or len(examples)]
    ids = SpecialIds(sp)
    policy = get_precision_policy(device)

    # Flatten to (example index, choice index, token ids) so choices from
    # different examples share a forward pass.
    flat: List[Tuple[int, int, List[int], int]] = []
    for ei, ex in enumerate(exs):
        prefix = encode_prompt(ex, sp, ids) + [ids.ans]
        for ci, choice in enumerate(ex.choices):
            ctoks = sp.encode(choice, out_type=int)
            flat.append((ei, ci, prefix + ctoks, len(ctoks)))

    scores: Dict[int, Dict[int, float]] = {i: {} for i in range(len(exs))}
    model.eval()
    for start in range(0, len(flat), batch_size):
        chunk = flat[start : start + batch_size]
        seqs = [c[2] for c in chunk]
        x, lengths = _pad_batch(seqs, ids.pad)
        x = x.to(device)
        with policy.autocast_ctx():
            logits, _ = model(x[:, :-1])
        logprobs = F.log_softmax(logits.float(), dim=-1)

        for row, (ei, ci, seq, n_ans) in enumerate(chunk):
            total = lengths[row]
            # Answer tokens occupy seq[total - n_ans : total]; the logits that
            # predict position t live at t - 1.
            tok_lp = 0.0
            for t in range(total - n_ans, total):
                tok_lp += logprobs[row, t - 1, seq[t]].item()
            scores[ei][ci] = tok_lp / max(1, n_ans)

    n_correct = 0
    by_task: Dict[str, List[int]] = {}
    per_example: List[dict] = []
    for ei, ex in enumerate(exs):
        pred_ci = max(scores[ei], key=scores[ei].get)
        pred = ex.choices[pred_ci]
        ok = int(pred == ex.answer)
        n_correct += ok
        by_task.setdefault(ex.task, []).append(ok)
        per_example.append({"uid": ex.uid, "task": ex.task, "pred": pred,
                            "gold": ex.answer, "correct": bool(ok)})

    return {
        "metric": "constrained_rank_accuracy",
        "n": len(exs),
        "accuracy": round(n_correct / len(exs), 4) if exs else 0.0,
        "by_task": {
            t: round(sum(v) / len(v), 4) for t, v in sorted(by_task.items())
        },
        "per_example": per_example,
    }


@torch.no_grad()
def generation_accuracy(
    model,
    examples: Sequence[Example],
    sp,
    device: torch.device,
    max_new_tokens: int = 64,
    batch_size: int = 32,
    max_examples: Optional[int] = None,
) -> dict:
    """
    Free-generation exact match: greedily continue from `<bos> {prompt} <sep>`
    and compare the span after the first generated `<ans>` to the gold answer.

    Generation is batched and stops early once every sequence in the batch has
    emitted `<eos>`.

    Returns:
        Dict with exact-match accuracy, per-task breakdown, the rate at which
        the model produced a parseable `<ans>` at all (a separate failure mode
        from answering wrongly), and a sample of generations for the report.
    """
    exs = list(examples)[: max_examples or len(examples)]
    ids = SpecialIds(sp)
    policy = get_precision_policy(device)
    ctx = model.cfg.context_length
    model.eval()

    # This model has a causal mask but no padding mask, and `<pad>` (id 0)
    # never occurred in pretraining, so its embedding is untrained — letting
    # pad tokens into the context would corrupt the generations. Batches are
    # therefore formed from prompts of IDENTICAL length, which needs no
    # padding at all. Results are reassembled in the original order.
    encoded = [(i, encode_prompt(ex, sp, ids)) for i, ex in enumerate(exs)]
    buckets: Dict[int, List[Tuple[int, List[int]]]] = {}
    for i, seq_ids in encoded:
        buckets.setdefault(len(seq_ids), []).append((i, seq_ids))

    results: Dict[int, Tuple[str, bool]] = {}
    for plen, items in sorted(buckets.items()):
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            seq = torch.tensor([s for _, s in chunk], dtype=torch.long, device=device)

            done = torch.zeros(len(chunk), dtype=torch.bool, device=device)
            for _ in range(max_new_tokens):
                window = seq[:, -ctx:]
                with policy.autocast_ctx():
                    logits, _ = model(window)
                nxt = logits[:, -1, :].argmax(dim=-1)
                nxt = torch.where(done, torch.full_like(nxt, ids.eos), nxt)
                seq = torch.cat([seq, nxt.unsqueeze(1)], dim=1)
                done = done | (nxt == ids.eos)
                if bool(done.all()):
                    break

            for row, (orig_i, _) in enumerate(chunk):
                gen = seq[row, plen:].tolist()
                if ids.eos in gen:
                    gen = gen[: gen.index(ids.eos)]
                if ids.ans in gen:
                    ans_ids = gen[gen.index(ids.ans) + 1:]
                    ok_parse = True
                else:
                    ans_ids = []
                    ok_parse = False
                ans_ids = [t for t in ans_ids if t != ids.pad]
                results[orig_i] = (sp.decode(ans_ids).strip(), ok_parse)

    outputs = [results[i][0] for i in range(len(exs))]
    parseable = [results[i][1] for i in range(len(exs))]

    n_correct = 0
    by_task: Dict[str, List[int]] = {}
    samples: List[dict] = []
    for ex, got, ok_parse in zip(exs, outputs, parseable):
        ok = int(got == ex.answer)
        n_correct += ok
        by_task.setdefault(ex.task, []).append(ok)
        if len(samples) < 40:
            samples.append({"uid": ex.uid, "task": ex.task, "prompt": ex.prompt,
                            "gold": ex.answer, "generated": got,
                            "parseable": ok_parse, "correct": bool(ok)})

    return {
        "metric": "free_generation_exact_match",
        "n": len(exs),
        "accuracy": round(n_correct / len(exs), 4) if exs else 0.0,
        "parseable_rate": round(sum(parseable) / len(parseable), 4) if parseable else 0.0,
        "by_task": {
            t: round(sum(v) / len(v), 4) for t, v in sorted(by_task.items())
        },
        "samples": samples,
    }
