"""
Phase 0 — score the two project checkpoints on the three test sets.

    pretrained (Phase 2 best.pt)   -> expected ~0: it has never seen <ans>
    full finetune (Phase 3 best.pt) -> the comparison row for the LoRA table

Also re-scores the project's original test_ood, to check this setup
reproduces the Phase 3 report (test_iid 0.874, test_ood 0.122).

Run:  python partA/eval_baselines.py
"""

import os

from shared import (FULL_FT_CKPT, OUT_DIR, PRETRAINED_CKPT, evaluate_test_sets,
                    get_device, load_model, load_sp, load_split, load_test_sets,
                    save_json)


def main():
    device = get_device()
    sp = load_sp()
    sets = load_test_sets()
    sets["project_test_ood"] = load_split("test_ood")

    results = {}
    for name, path in [("pretrained", PRETRAINED_CKPT), ("full_finetune", FULL_FT_CKPT)]:
        model = load_model(path, device)
        results[name] = evaluate_test_sets(model, sp, device, sets)
        print(name, {k: v["accuracy"] for k, v in results[name].items()})

    save_json(results, os.path.join(OUT_DIR, "baselines.json"))


if __name__ == "__main__":
    main()
