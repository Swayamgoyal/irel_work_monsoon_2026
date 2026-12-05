"""
Phase 0 — build the three test sets the brief asks for.

    seen entities   = the project's existing test_iid (train name pool,
                      train templates, train attributes; prompts never seen)
    unseen entities = held-out NAME pool  + train templates + train attributes
    unseen wording  = train name pool     + held-out TEMPLATES + train attributes

The project's own test_ood changes four things at once (names, templates,
the held-out 'strength' attribute, and 4-entity chains), so a drop on it
cannot be blamed on any one of them. Here exactly ONE axis moves per set.

Both new sets reuse the project's own generator (common/synth/engine.py)
unchanged. Only three small hooks are overridden:
    which name pool to draw from, which template kind to use, and which
    attributes are allowed.
The name pools are rebuilt with the project's seed (42), so "held-out names"
means exactly the 14 names that were never in any training split.

Tasks are T1-T5 (the same five tasks as train and test_iid), 600 each.
Every new prompt is checked against every prompt in train/val/test_iid/
test_ood, so no test prompt is a copy of anything the model trained on.

Run:  python partA/build_test_sets.py
"""

import os
import shutil

import sentencepiece as spm

from shared import LANG_SPEC, PHASE3_DATA, SP_MODEL, TEST_DIR, TEST_SETS, save_json

from common.synth.engine import (
    Generator, LanguageSpec, NamePools, _prompt_hash, audit_shortcuts,
    generate_split, read_jsonl, write_jsonl,
)
from common.synth.schema import IID_TASKS

PROJECT_SEED = 42      # the seed the project used -> identical name pools
NEW_SEED = 2026        # a fresh RNG stream for the new examples
N_PER_SET = 3000       # same size as test_iid


class FixedPools:
    """Name pools that always hand out one chosen pool, whatever the split."""

    def __init__(self, pools: NamePools, use: str):
        self.train, self.ood = pools.train, pools.ood
        self._chosen = pools.ood if use == "ood" else pools.train

    def for_split(self, split):
        return self._chosen


class OneAxisGenerator(Generator):
    """The project generator with names / templates chosen independently."""

    def __init__(self, spec, pools, seed, names: str, templates: str):
        super().__init__(spec, FixedPools(pools, names), seed)
        self.template_kind = templates

    def _kind(self, split):
        return self.template_kind

    def _attribute_candidates(self, split, numeric_only=False):
        # Training attributes only (age / weight / wealth). 'strength' stays
        # out so it cannot be the reason accuracy moves.
        cands = self.spec.train_attributes()
        if numeric_only:
            cands = [a for a in cands if self.spec.attributes[a].get("numeric")]
        return cands


def main():
    spec = LanguageSpec(LANG_SPEC)
    spec.sp_model = SP_MODEL
    sp = spm.SentencePieceProcessor(model_file=SP_MODEL)
    pools = NamePools(spec, PROJECT_SEED)

    # Every prompt that already exists anywhere in Phase 3.
    existing = {s: read_jsonl(os.path.join(PHASE3_DATA, f"{s}.jsonl"))
                for s in ("train", "val", "test_iid", "test_ood")}
    seen_hashes = {_prompt_hash(ex.prompt) for exs in existing.values() for ex in exs}
    train_names = {n for n, _ in pools.train}
    ood_names = {n for n, _ in pools.ood}
    ood_template_ids = {t["id"] for c in spec.templates.values() for t in c
                        if t["split"] == "ood"}

    os.makedirs(TEST_DIR, exist_ok=True)

    # 1) seen entities = the project's test_iid, copied as-is.
    shutil.copyfile(os.path.join(PHASE3_DATA, "test_iid.jsonl"), TEST_SETS["seen_entities"])

    # 2) and 3): one held-out axis each.
    configs = {
        "unseen_entities": dict(names="ood", templates="train"),
        "unseen_wording": dict(names="train", templates="ood"),
    }
    report = {"seen_entities": {"source": "project test_iid (copied)",
                                "n": len(existing["test_iid"])}}
    for i, (name, cfg) in enumerate(configs.items()):
        gen = OneAxisGenerator(spec, pools, NEW_SEED + i, **cfg)
        exs = generate_split(gen, name, N_PER_SET, IID_TASKS, seen_hashes, sp=sp)

        # Leakage checks, asserted rather than claimed.
        used_names = {n for ex in exs for n in ex.meta.get("entities", [])}
        used_tmpl = {t for ex in exs for t in ex.meta.get("template_ids", [])}
        if cfg["names"] == "ood":
            assert used_names <= ood_names, "a training name leaked into unseen_entities"
            assert not (used_tmpl & ood_template_ids), "a held-out template leaked in"
        else:
            assert used_names <= train_names, "a held-out name leaked into unseen_wording"
        assert all(ex.meta.get("attribute") != "strength" for ex in exs)

        write_jsonl(TEST_SETS[name], exs)
        by_task = {}
        for ex in exs:
            by_task[ex.task] = by_task.get(ex.task, 0) + 1
        report[name] = {
            "names_from": cfg["names"], "templates_from": cfg["templates"],
            "n": len(exs), "by_task": by_task,
            "n_distinct_names": len(used_names),
            "template_ids_used": sorted(used_tmpl),
            "shortcut_baselines": audit_shortcuts(exs),
        }
        print(f"{name}: {len(exs)} examples, {len(used_names)} names, "
              f"templates {sorted(used_tmpl)}")

    save_json(report, os.path.join(TEST_DIR, "test_sets_metadata.json"))
    print("wrote", TEST_DIR)


if __name__ == "__main__":
    main()
