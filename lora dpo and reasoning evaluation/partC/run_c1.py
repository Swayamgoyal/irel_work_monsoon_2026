"""
C1 — Does thinking longer help?  Qwen2.5-1.5B-Instruct on 20 Punjabi problems.

Conditions (prompts are in Punjabi, like the problems):
    direct   greedy decoding, "give only the final number"
    cot      zero-shot chain of thought, greedy ("let's think step by step,
             end with 'ਉੱਤਰ: <number>'")
    sc5      self-consistency: the CoT prompt sampled 5 times
             (temperature 0.7, top-p 0.95), majority vote over the
             checker-normalised answers (so 0.05 and 1/20 are one vote)

Reported per condition: accuracy on standard and on modified problems
separately, and mean generated tokens (for sc5 both per sample and per
problem = 5 samples). For modified problems we also count how often the
model gave the familiar TEMPLATE answer instead.

All generations are saved: C2 builds its judge pairs from them.

Run:  python partC/run_c1.py            (generate + score)
      python partC/run_c1.py --rescore  (re-score saved generations only)
"""

import json
import os
import sys
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from checker import extract_answer, is_correct, same_value, to_fraction  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
PROBLEMS = os.path.join(ROOT, "data", "c1_problems.jsonl")
OUT_DIR = os.path.join(ROOT, "outputs", "partC")
SEED = 1234
N_SC = 5

DIRECT_INSTR = "ਸਿਰਫ਼ ਅੰਤਿਮ ਉੱਤਰ ਇੱਕ ਸੰਖਿਆ ਵਜੋਂ ਲਿਖੋ। ਕੋਈ ਵਿਆਖਿਆ ਨਾ ਦਿਓ।"
COT_INSTR = "ਆਓ ਕਦਮ-ਦਰ-ਕਦਮ ਸੋਚੀਏ। ਅੰਤ ਵਿੱਚ ਆਖਰੀ ਲਾਈਨ ਵਿੱਚ 'ਉੱਤਰ: <ਸੰਖਿਆ>' ਲਿਖੋ।"


def build_prompt(tok, problem, instruction):
    msgs = [{"role": "user", "content": f"{problem}\n{instruction}"}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(model, tok, prompt, max_new, sample=False, n=1):
    enc = tok(prompt, return_tensors="pt").to(model.device)
    kw = dict(max_new_tokens=max_new, pad_token_id=tok.eos_token_id)
    if sample:
        kw.update(do_sample=True, temperature=0.7, top_p=0.95, num_return_sequences=n)
    else:
        kw.update(do_sample=False)
    out = model.generate(**enc, **kw)
    plen = enc["input_ids"].shape[1]
    res = []
    for seq in out:
        gen = seq[plen:]
        # count real generated tokens: stop at the first end-of-turn / eos
        ids = gen.tolist()
        stops = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
        n_tok = next((i + 1 for i, t in enumerate(ids) if t in stops), len(ids))
        res.append((tok.decode(gen[:n_tok], skip_special_tokens=True).strip(), n_tok))
    return res


def majority(outputs):
    """Majority vote over normalised answers; ties go to the earliest sample."""
    vals = [extract_answer(o) for o in outputs]
    groups = []                      # [(value, count, first_index)]
    for i, v in enumerate(vals):
        if v is None:
            continue
        for g in groups:
            if same_value(g[0], v):
                g[1] += 1
                break
        else:
            groups.append([v, 1, i])
    if not groups:
        return None, vals
    best = max(groups, key=lambda g: (g[1], -g[2]))
    return best[0], vals


def summarize(rows, key_correct, key_tokens):
    out = {}
    for typ in ("standard", "modified", "all"):
        sel = [r for r in rows if typ == "all" or r["type"] == typ]
        out[typ] = {"n": len(sel),
                    "accuracy": round(sum(r[key_correct] for r in sel) / len(sel), 3)}
    out["mean_generated_tokens"] = round(sum(r[key_tokens] for r in rows) / len(rows), 1)
    return out


def main():
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    problems = [json.loads(l) for l in open(PROBLEMS, encoding="utf-8")]
    rows = []
    for p in problems:
        r = {k: p[k] for k in ("id", "type", "answer")}
        r["template_answer"] = p.get("template_answer")

        (d_out, d_n), = generate(model, tok, build_prompt(tok, p["problem"], DIRECT_INSTR), 64)
        (c_out, c_n), = generate(model, tok, build_prompt(tok, p["problem"], COT_INSTR), 768)
        sc = generate(model, tok, build_prompt(tok, p["problem"], COT_INSTR), 768,
                      sample=True, n=N_SC)
        r.update({"direct_output": d_out, "direct_tokens": d_n,
                  "cot_output": c_out, "cot_tokens": c_n,
                  "sc_outputs": [o for o, _ in sc], "sc_tokens": [n for _, n in sc]})
        score(r)
        rows.append(r)
        print(f"{p['id']}: gold {p['answer']} | direct {r['direct_pred']} ({d_n} tok) | "
              f"cot {r['cot_pred']} ({c_n} tok) | sc5 {r['sc_vote']} votes {r['sc_sample_preds']}")
    write_outputs(rows)


def score(r):
    """Checker-based fields for one problem (re-runnable on saved outputs)."""
    gold = r["answer"]
    vote, votes = majority(r["sc_outputs"])
    r.update({
        "direct_pred": str(extract_answer(r["direct_output"])),
        "direct_correct": is_correct(r["direct_output"], gold),
        "cot_pred": str(extract_answer(r["cot_output"])),
        "cot_correct": is_correct(r["cot_output"], gold),
        "sc_sample_preds": [str(v) for v in votes],
        "sc_sample_correct": [is_correct(o, gold) for o in r["sc_outputs"]],
        "sc_vote": str(vote),
        "sc_correct": same_value(vote, to_fraction(gold)),
        "sc_tokens_total": sum(r["sc_tokens"]),
        "sc_tokens_per_sample": sum(r["sc_tokens"]) / len(r["sc_tokens"]),
    })
    if r["type"] == "modified":
        t = to_fraction(r["template_answer"])
        r["template_fallback"] = {
            "direct": same_value(extract_answer(r["direct_output"]), t),
            "cot": same_value(extract_answer(r["cot_output"]), t),
            "sc5": same_value(vote, t),
        }


def write_outputs(rows):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "c1_generations.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    results = {
        "model": MODEL_ID,
        "direct": summarize(rows, "direct_correct", "direct_tokens"),
        "zero_shot_cot": summarize(rows, "cot_correct", "cot_tokens"),
        "self_consistency_5": {**summarize(rows, "sc_correct", "sc_tokens_total"),
                               "mean_tokens_per_sample": round(
                                   sum(r["sc_tokens_per_sample"] for r in rows) / len(rows), 1)},
        "sc_individual_samples_accuracy": round(
            sum(sum(r["sc_sample_correct"]) for r in rows) / (N_SC * len(rows)), 3),
        "modified_template_fallback": {
            c: sum(r["template_fallback"][c] for r in rows if r["type"] == "modified")
            for c in ("direct", "cot", "sc5")},
        "unparseable": {
            "direct": sum(r["direct_pred"] == "None" for r in rows),
            "cot": sum(r["cot_pred"] == "None" for r in rows),
            "sc_samples": sum(v == "None" for r in rows for v in r["sc_sample_preds"]),
        },
        "hit_token_limit": {
            "direct_64": sum(r["direct_tokens"] >= 64 for r in rows),
            "cot_768": sum(r["cot_tokens"] >= 768 for r in rows),
            "sc_768": sum(n >= 768 for r in rows for n in r["sc_tokens"]),
        },
    }
    with open(os.path.join(OUT_DIR, "c1_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))


def rescore():
    """Re-apply the checker to saved generations (no model needed)."""
    rows = [json.loads(l) for l in open(os.path.join(OUT_DIR, "c1_generations.jsonl"),
                                         encoding="utf-8")]
    for r in rows:
        score(r)
    write_outputs(rows)


if __name__ == "__main__":
    if "--rescore" in sys.argv:
        rescore()
    else:
        main()
