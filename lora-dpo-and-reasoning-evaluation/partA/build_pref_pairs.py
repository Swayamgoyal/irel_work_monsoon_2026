"""
A3 — preference pairs for DPO, built ONLY from the Phase 3 training split.

Each pair shares one prompt and has two replies in the Phase 3 format
("rationale <ans> answer"):

    chosen   = the gold reply (correct rationale, correct answer)
    rejected = a plausible WRONG reply: the reasoning a model would write if
               it misread the premises, i.e. the gold rationale with two
               key items swapped, ending in the matching wrong answer.

How each task's rejected reply is made (always internally consistent, so the
model is pushed away from a coherent wrong derivation, not from noise):

    (after every swap, adjectives are re-inflected for the new subject's
    gender, so the rejected reply is grammatical: no gender-mismatch cue)

    T1 pair         swap the two entities  -> "B is X-er than A", answer B
    T2 3-chain      swap the two chain ends -> the chain runs backwards,
                    answer = the opposite extreme
    T3 verify       swap the two chain ends -> the asked relation flips,
                    answer = the opposite yes/no
    T4 numeric      swap the two entities in the value statement -> answer
                    = the other entity named in the rationale
    T5 three-way    swap the two number words -> more <-> less
                    ("equal" items are skipped: a swap changes nothing)

Leakage control (asserted below, not just claimed):
    - source examples come from train.jsonl only
    - every entity name in a pair is in the TRAINING name pool, so no test
      entity from "unseen entities" can appear
    - every template id is a training template, so no held-out wording from
      "unseen wording" can appear
    - no pair prompt equals any prompt in any of the three test sets or the
      project's test_ood / val (prompt-hash check)

Run:  python partA/build_pref_pairs.py      -> data/pref_pairs.jsonl
"""

import json
import os
import random

import sentencepiece as spm

from shared import DATA_DIR, LANG_SPEC, SP_MODEL, TEST_SETS, load_split, save_json

from common.normalize import assert_tokenizer_clean
from common.synth.engine import LanguageSpec, NamePools, _prompt_hash, read_jsonl
from common.synth.schema import T1_PAIR, T2_CHAIN3, T3_VERIFY, T4_NUMERIC, T5_THREEWAY

N_PER_TASK = 400          # 5 tasks x 400 = 2,000 pairs (brief: at least 1,000)
SEED = 0
OUT = os.path.join(DATA_DIR, "pref_pairs.jsonl")
PUNCT = ".؟،"


def swap_words(text: str, a: str, b: str) -> str:
    """Swap whole words a <-> b (punctuation stuck to a word is kept)."""
    out = []
    for tok in text.split(" "):
        core = tok.rstrip(PUNCT)
        tail = tok[len(core):]
        if core == a:
            core = b
        elif core == b:
            core = a
        out.append(core + tail)
    return " ".join(out)


def fix_agreement(text: str, spec) -> str:
    """
    Sindhi adjectives agree in gender with the clause subject (وڏو m / وڏي f).
    After swapping names the subject may change gender, so re-inflect every
    adjective to agree with the first name of its clause. Clauses end at
    '۽' or at a word ending in '.'. Applied to a GOLD rationale this must
    change nothing, which main() asserts as a self-check.
    """
    gender = {n: "m" for n in spec.names["male"]}
    gender.update({n: "f" for n in spec.names["female"]})
    adj = {}
    for attr, a in spec.attributes.items():
        for pole in ("high", "low"):
            for form in a[pole].values():
                adj[form] = (attr, pole)
    out, subject = [], None
    for tok in text.split(" "):
        core = tok.rstrip(PUNCT)
        tail = tok[len(core):]
        if core in gender and subject is None:
            subject = core
        elif core in adj and subject is not None:
            attr, pole = adj[core]
            core = spec.attributes[attr][pole][gender[subject]]
        out.append(core + tail)
        if core == "۽" or tail.startswith("."):
            subject = None
    return " ".join(out)


def reply(rationale: str, answer: str) -> str:
    return f"{rationale} <ans> {answer}"


def make_rejected(ex, spec):
    """Return (rejected_rationale, rejected_answer) or None to skip."""
    m, labels = ex.meta, spec.labels
    if ex.task == T1_PAIR:
        a, b = m["entities"]
        wrong = b if ex.answer == a else a
        return swap_words(ex.rationale, ex.answer, wrong), wrong
    if ex.task == T2_CHAIN3:
        first, last = m["gold_order"][0], m["gold_order"][-1]
        wrong = last if ex.answer == first else first
        return swap_words(ex.rationale, first, last), wrong
    if ex.task == T3_VERIFY:
        first, last = m["gold_order"][0], m["gold_order"][-1]
        wrong = labels["no"] if ex.answer == labels["yes"] else labels["yes"]
        return swap_words(ex.rationale, first, last), wrong
    if ex.task == T4_NUMERIC:
        named = [e for e in m["entities"] if f" {e} " in f" {ex.rationale} "]
        others = [e for e in named if e != ex.answer]
        if ex.answer not in named or len(others) != 1:
            return None
        return swap_words(ex.rationale, ex.answer, others[0]), others[0]
    if ex.task == T5_THREEWAY:
        if m["gold_label"] == "equal":
            return None
        n1, n2 = (spec.numbers[v] for v in m["values"])
        wrong = labels["less"] if m["gold_label"] == "more" else labels["more"]
        return swap_words(ex.rationale, n1, n2), wrong
    return None


def main():
    spec = LanguageSpec(LANG_SPEC)
    sp = spm.SentencePieceProcessor(model_file=SP_MODEL)
    pools = NamePools(spec, 42)
    train_names = {n for n, _ in pools.train}
    train_tmpl = {t["id"] for c in spec.templates.values() for t in c if t["split"] == "train"}
    # Words that are BOTH a name and an adjective/label (e.g. امير = the name
    # Amir and the adjective 'rich'): a word swap would hit both, so skip.
    adjectives = {w for a in spec.attributes.values() for pole in ("high", "low")
                  for w in a[pole].values()} | set(spec.labels.values())

    test_hashes = set()
    for path in list(TEST_SETS.values()):
        test_hashes |= {_prompt_hash(e.prompt) for e in read_jsonl(path)}
    for s in ("val", "test_ood"):
        test_hashes |= {_prompt_hash(e.prompt) for e in load_split(s)}

    train = load_split("train")
    rng = random.Random(SEED)
    rng.shuffle(train)

    pairs, per_task, skipped = [], {}, {}
    for ex in train:
        if per_task.get(ex.task, 0) >= N_PER_TASK:
            continue
        if set(ex.meta.get("entities", [])) & adjectives:
            skipped["name_is_also_adjective"] = skipped.get("name_is_also_adjective", 0) + 1
            continue
        rej = make_rejected(ex, spec)
        if rej is None:
            skipped[ex.task] = skipped.get(ex.task, 0) + 1
            continue
        rej_rat, rej_ans = rej
        assert fix_agreement(ex.rationale, spec) == ex.rationale, ex.uid  # self-check
        rej_rat = fix_agreement(rej_rat, spec)
        assert rej_ans != ex.answer and rej_ans in ex.choices + list(spec.labels.values())
        assert rej_rat != ex.rationale or ex.task == T5_THREEWAY

        # Leakage asserts.
        assert set(ex.meta["entities"]) <= train_names, ex.uid
        assert set(ex.meta["template_ids"]) <= train_tmpl, ex.uid
        assert _prompt_hash(ex.prompt) not in test_hashes, ex.uid
        assert_tokenizer_clean(sp, rej_rat, f"{ex.uid} rejected")

        pairs.append({
            "uid": f"pref-{len(pairs)}", "source_uid": ex.uid, "task": ex.task,
            "prompt": ex.prompt,
            "chosen": reply(ex.rationale, ex.answer),
            "rejected": reply(rej_rat, rej_ans),
            "chosen_rationale": ex.rationale, "chosen_answer": ex.answer,
            "rejected_rationale": rej_rat, "rejected_answer": rej_ans,
        })
        per_task[ex.task] = per_task.get(ex.task, 0) + 1

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    meta = {"n_pairs": len(pairs), "per_task": per_task, "skipped": skipped,
            "source": "Phase 3 train.jsonl only", "seed": SEED,
            "leakage_checks": ["names subset of training pool",
                               "template ids subset of training templates",
                               "no prompt hash shared with val/test sets"]}
    save_json(meta, os.path.join(DATA_DIR, "pref_pairs_metadata.json"))
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
