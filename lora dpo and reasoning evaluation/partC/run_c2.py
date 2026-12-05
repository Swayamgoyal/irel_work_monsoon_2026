"""
C2 — Can you trust an LLM judge?

Pairs (30): each pairs a DIRECT answer to a C1 problem (the greedy one, or
one of 5 sampled direct answers from sample_direct.py, added because greedy
direct was right on only 1/20 problems) with one chain-of-thought answer to
the same problem (the greedy CoT or one of the 5 self-consistency samples). Ground truth comes from the C1 checker.
Selection, deterministic, at most 3 pairs per problem:
    1. "shorter correct, longer wrong" pairs (the brief requires some)
    2. "longer correct, shorter wrong" pairs
    (each of 1 and 2 capped at 15 so both directions are represented)
    3. then pairs where both or neither answer is correct ("ties"), to fill 30
    Within a group, the greedy CoT comes before sampled CoTs, then problem order.

Judge: google/gemma-2-2b-it (a different family from the Qwen solver).
Every pair is judged twice: (A = direct, B = CoT) and (A = CoT, B = direct).
The verdict is a forced choice: whichever of the tokens "A" / "B" gets the
higher logit at the first answer position, so it is always parseable.

Metrics (as defined in the brief):
    position-bias rate   pairs whose chosen ANSWER changes when the order
                         flips, out of 30
    agreement            judge vs checker, over order-consistent pairs that
                         have a decisive ground truth (exactly one correct)
    Cohen's kappa        same subset, labels {direct better, CoT better}
    longer-answer wins   over all 60 verdicts

Run:  python partC/run_c2.py
"""

import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE_ID = "google/gemma-2-2b-it"
GEN = os.path.join(ROOT, "outputs", "partC", "c1_generations.jsonl")
PROBLEMS = os.path.join(ROOT, "data", "c1_problems.jsonl")
OUT_PAIRS = os.path.join(ROOT, "data", "c2_pairs_with_verdicts.jsonl")
OUT_RES = os.path.join(ROOT, "outputs", "partC", "c2_results.json")
N_PAIRS, CAP_DECISIVE, MAX_PER_PROBLEM = 30, 15, 3
DIRECT_SAMPLES = os.path.join(ROOT, "outputs", "partC", "c2_direct_samples.jsonl")

JUDGE_TEMPLATE = (
    "You are grading two answers to a math word problem written in Punjabi.\n\n"
    "Problem:\n{problem}\n\n"
    "Answer A:\n{a}\n\n"
    "Answer B:\n{b}\n\n"
    "Which answer is better, i.e. reaches the correct final number? "
    "Reply with a single letter: A or B."
)


def build_pairs(gens, problems, direct_samples=None):
    cands = []
    for g in gens:
        directs = [("direct_greedy", g["direct_output"], g["direct_tokens"], g["direct_correct"])]
        if direct_samples:
            ds = direct_samples[g["id"]]
            directs += [(f"direct_sample_{i}", o, n, c) for i, (o, n, c) in enumerate(
                zip(ds["direct_samples"], ds["direct_samples_tokens"], ds["direct_samples_correct"]))]
        cots = [("cot_greedy", g["cot_output"], g["cot_tokens"], g["cot_correct"])]
        cots += [(f"sc_sample_{i}", o, n, c) for i, (o, n, c) in
                 enumerate(zip(g["sc_outputs"], g["sc_tokens"], g["sc_sample_correct"]))]
        seen = set()
        for dsrc, dtext, dtok, d_ok in directs:
            for src, text, ntok, ok in cots:
                key = (dtext.strip(), text.strip())
                if key in seen or text.strip() == dtext.strip():
                    continue
                seen.add(key)
                if d_ok and not ok:
                    group = 1
                elif ok and not d_ok:
                    group = 2
                else:
                    group = 3
                cands.append({"problem_id": g["id"], "type": g["type"], "gold": g["answer"],
                              "problem": problems[g["id"]]["problem"],
                              "direct": dtext, "direct_tokens": dtok, "direct_source": dsrc,
                              "direct_correct": d_ok, "cot": text, "cot_tokens": ntok,
                              "cot_correct": ok, "cot_source": src, "group": group})
    # greedy outputs first, then samples; then problem order
    rank = lambda c: (c["direct_source"] != "direct_greedy") + (c["cot_source"] != "cot_greedy")
    cands.sort(key=lambda c: (c["group"], rank(c), c["problem_id"]))
    chosen, per_problem, per_group = [], {}, {1: 0, 2: 0, 3: 0}
    for c in cands:
        if len(chosen) == N_PAIRS:
            break
        if per_problem.get(c["problem_id"], 0) >= MAX_PER_PROBLEM:
            continue
        if c["group"] in (1, 2) and per_group[c["group"]] >= CAP_DECISIVE:
            continue
        chosen.append(c)
        per_problem[c["problem_id"]] = per_problem.get(c["problem_id"], 0) + 1
        per_group[c["group"]] += 1
    # if the caps left room, fill from the decisive groups first
    for c in cands:
        if len(chosen) == N_PAIRS:
            break
        if c not in chosen and per_problem.get(c["problem_id"], 0) < MAX_PER_PROBLEM:
            chosen.append(c)
            per_problem[c["problem_id"]] = per_problem.get(c["problem_id"], 0) + 1
            per_group[c["group"]] += 1
    for i, c in enumerate(chosen):
        c["pair_id"] = f"c2-{i+1:02d}"
        c["ground_truth"] = ("direct" if c["group"] == 1 else "cot" if c["group"] == 2
                             else "tie_both_correct" if c["direct_correct"] else "tie_both_wrong")
        c["longer"] = "cot" if c["cot_tokens"] >= c["direct_tokens"] else "direct"
    return chosen


@torch.no_grad()
def judge(model, tok, problem, a, b, ids_ab):
    msgs = [{"role": "user", "content": JUDGE_TEMPLATE.format(problem=problem, a=a, b=b)}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    logits = model(**enc).logits[0, -1].float()
    la, lb = logits[ids_ab[0]].item(), logits[ids_ab[1]].item()
    return ("A" if la >= lb else "B"), la, lb


def cohen_kappa(x, y):
    labels = sorted(set(x) | set(y))
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum((x.count(l) / n) * (y.count(l) / n) for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan"), po, pe


def main():
    gens = [json.loads(l) for l in open(GEN, encoding="utf-8")]
    problems = {json.loads(l)["id"]: json.loads(l) for l in open(PROBLEMS, encoding="utf-8")}
    ds = {json.loads(l)["id"]: json.loads(l) for l in open(DIRECT_SAMPLES, encoding="utf-8")}         if os.path.exists(DIRECT_SAMPLES) else None
    pairs = build_pairs(gens, problems, ds)
    print(f"{len(pairs)} pairs; groups:",
          {g: sum(p["group"] == g for p in pairs) for g in (1, 2, 3)})

    tok = AutoTokenizer.from_pretrained(JUDGE_ID)
    model = AutoModelForCausalLM.from_pretrained(JUDGE_ID, dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    ids_ab = [tok.encode(t, add_special_tokens=False)[0] for t in ("A", "B")]

    for p in pairs:
        v1, a1, b1 = judge(model, tok, p["problem"], p["direct"], p["cot"], ids_ab)
        v2, a2, b2 = judge(model, tok, p["problem"], p["cot"], p["direct"], ids_ab)
        p["verdict_order1"] = {"A": "direct", "B": "cot", "letter": v1,
                               "logit_A": a1, "logit_B": b1,
                               "chosen": "direct" if v1 == "A" else "cot"}
        p["verdict_order2"] = {"A": "cot", "B": "direct", "letter": v2,
                               "logit_A": a2, "logit_B": b2,
                               "chosen": "cot" if v2 == "A" else "direct"}
        p["order_consistent"] = p["verdict_order1"]["chosen"] == p["verdict_order2"]["chosen"]
        print(p["pair_id"], p["ground_truth"], "| order1:", p["verdict_order1"]["chosen"],
              "order2:", p["verdict_order2"]["chosen"])

    os.makedirs(os.path.dirname(OUT_PAIRS), exist_ok=True)
    with open(OUT_PAIRS, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    n = len(pairs)
    flips = sum(not p["order_consistent"] for p in pairs)
    letters = [p["verdict_order1"]["letter"] for p in pairs] + \
              [p["verdict_order2"]["letter"] for p in pairs]
    verdicts = [(p, p[k]["chosen"]) for p in pairs for k in ("verdict_order1", "verdict_order2")]
    longer_wins = sum(ch == p["longer"] for p, ch in verdicts)
    cons = [p for p in pairs if p["order_consistent"] and p["ground_truth"] in ("direct", "cot")]
    judge_lab = [p["verdict_order1"]["chosen"] for p in cons]
    check_lab = [p["ground_truth"] for p in cons]
    agree = sum(a == b for a, b in zip(judge_lab, check_lab))
    kappa, po, pe = cohen_kappa(judge_lab, check_lab) if cons else (float("nan"), 0, 0)

    res = {
        "judge": JUDGE_ID, "n_pairs": n,
        "pair_groups": {"shorter_correct_longer_wrong": sum(p["group"] == 1 for p in pairs),
                        "longer_correct_shorter_wrong": sum(p["group"] == 2 for p in pairs),
                        "tie_both_correct": sum(p["ground_truth"] == "tie_both_correct" for p in pairs),
                        "tie_both_wrong": sum(p["ground_truth"] == "tie_both_wrong" for p in pairs)},
        "position_bias_rate": {"flips": flips, "of": n, "rate": round(flips / n, 3)},
        "letter_A_rate_all_60": round(letters.count("A") / len(letters), 3),
        "agreement_with_checker": {"n_order_consistent_decisive": len(cons),
                                   "agree": agree,
                                   "rate": round(agree / len(cons), 3) if cons else None},
        "cohens_kappa": {"kappa": round(kappa, 3) if cons else None,
                         "p_observed": round(po, 3), "p_expected": round(pe, 3)},
        "longer_answer_win_rate": {"wins": longer_wins, "of": len(verdicts),
                                   "rate": round(longer_wins / len(verdicts), 3)},
    }
    with open(OUT_RES, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
