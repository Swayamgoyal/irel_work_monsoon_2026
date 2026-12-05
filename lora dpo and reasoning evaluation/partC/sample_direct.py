"""
C2 helper — extra DIRECT answers for building judge pairs.

Qwen's greedy direct answers are right on only 1 of 20 Punjabi problems,
which leaves C2 with almost no "shorter answer correct, longer wrong" pairs
and few pairs with a decisive ground truth. So for C2 only, the same direct
prompt is also SAMPLED 5 times per problem (temperature 0.7, top-p 0.95).
These are still direct answers to the same problems; the C1 results do not
use them.

Run:  python partC/sample_direct.py   -> outputs/partC/c2_direct_samples.jsonl
"""

import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from checker import extract_answer, is_correct  # noqa: E402
from run_c1 import DIRECT_INSTR, MODEL_ID, OUT_DIR, PROBLEMS, build_prompt, generate  # noqa: E402

N = 5
SEED = 4321


def main():
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    rows = []
    for l in open(PROBLEMS, encoding="utf-8"):
        p = json.loads(l)
        outs = generate(model, tok, build_prompt(tok, p["problem"], DIRECT_INSTR), 64,
                        sample=True, n=N)
        rows.append({"id": p["id"], "answer": p["answer"],
                     "direct_samples": [o for o, _ in outs],
                     "direct_samples_tokens": [n for _, n in outs],
                     "direct_samples_pred": [str(extract_answer(o)) for o, _ in outs],
                     "direct_samples_correct": [is_correct(o, p["answer"]) for o, _ in outs]})
        print(p["id"], "gold", p["answer"], rows[-1]["direct_samples_pred"])
    with open(os.path.join(OUT_DIR, "c2_direct_samples.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_ok = sum(sum(r["direct_samples_correct"]) for r in rows)
    print(f"sampled direct answers correct: {n_ok}/{N * len(rows)}")


if __name__ == "__main__":
    main()
