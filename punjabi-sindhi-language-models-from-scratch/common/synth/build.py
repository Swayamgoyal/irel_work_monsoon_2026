"""
Dataset build driver: generate all four splits for one language and write
them out with a full provenance/audit record.
============================================================================
Called by the thin per-language entry points
`{punjabi,sindhi}/reasoning/generate.py`.

Everything needed to defend the dataset in the report is computed here and
written to `dataset_metadata.json`: split sizes, per-task counts, sequence
length statistics against the real tokenizer, the entity-name partition,
which templates and attributes were held out, hard assertions that the
leakage controls actually hold, and the shortcut baselines a non-reasoning
model could reach.
"""

import json
import os
from typing import Dict, List

import sentencepiece as spm

from common.synth.engine import (
    Generator,
    LanguageSpec,
    NamePools,
    audit_shortcuts,
    generate_split,
    write_jsonl,
)
from common.synth.schema import (
    ALL_SPLITS,
    IID_TASKS,
    T6_CHAIN4,
    TEST_IID,
    TEST_OOD,
    TRAIN,
    VAL,
    Example,
)
from common.utils.logging_setup import get_logger

logger = get_logger(__name__)

DEFAULT_SIZES = {TRAIN: 30000, VAL: 3000, TEST_IID: 3000, TEST_OOD: 3000}


def _length_stats(sp, examples: List[Example]) -> dict:
    """
    Token-length statistics for the full `prompt <sep> rationale <ans> answer`
    sequence. Everything must fit inside the model's 256-token context —
    learned absolute positional embeddings give it no representation beyond
    that — so this is a hard constraint, checked here rather than discovered
    as a truncation bug during finetuning.
    """
    lens = []
    for ex in examples:
        # +3 for <bos>, <sep>, <ans>; +1 for <eos>.
        n = (
            len(sp.encode(ex.prompt, out_type=int))
            + len(sp.encode(ex.rationale, out_type=int))
            + len(sp.encode(ex.answer, out_type=int))
            + 4
        )
        lens.append(n)
    lens.sort()
    return {
        "min": lens[0],
        "median": lens[len(lens) // 2],
        "p95": lens[int(len(lens) * 0.95)],
        "max": lens[-1],
        "mean": round(sum(lens) / len(lens), 1),
    }


def _assert_leakage_controls(splits: Dict[str, List[Example]], pools: NamePools) -> dict:
    """
    Verify — not merely assert in prose — that every holdout actually holds.

    Raises:
        AssertionError: If any control is violated, so a broken dataset can
            never be silently trained on.
    """
    train_names = {n for n, _ in pools.train}
    ood_names = {n for n, _ in pools.ood}
    assert not (train_names & ood_names), "name pools overlap"

    def names_used(exs):
        out = set()
        for ex in exs:
            out.update(ex.meta.get("entities", []))
        return out

    iid_used = set()
    for split in (TRAIN, VAL, TEST_IID):
        iid_used |= names_used(splits[split])
    ood_used = names_used(splits[TEST_OOD])
    assert not (iid_used & ood_used), (
        f"entity names leaked into test_ood: {sorted(iid_used & ood_used)[:5]}"
    )

    prompts = {}
    for split, exs in splits.items():
        for ex in exs:
            assert ex.prompt not in prompts, (
                f"duplicate prompt across {prompts[ex.prompt]} and {split}"
            )
            prompts[ex.prompt] = split

    iid_templates = set()
    for split in (TRAIN, VAL, TEST_IID):
        for ex in splits[split]:
            iid_templates.update(ex.meta.get("template_ids", []))

    return {
        "train_pool_size": len(train_names),
        "ood_pool_size": len(ood_names),
        "name_pools_disjoint": True,
        "no_ood_name_in_training_splits": True,
        "all_prompts_globally_unique": True,
        "iid_template_ids_used": sorted(iid_templates),
    }


def build_dataset(
    spec_path: str,
    out_dir: str,
    seed: int = 42,
    sizes: Dict[str, int] = None,
) -> dict:
    """
    Generate and write all four splits for one language.

    Args:
        spec_path: Path to that language's `language_spec.yaml`.
        out_dir: Directory to write `{split}.jsonl` and
            `dataset_metadata.json` into.
        seed: RNG seed. The same seed reproduces the dataset byte-for-byte.
        sizes: Optional per-split target sizes; defaults to
            30k/3k/3k/3k.

    Returns:
        The metadata dict that was written to disk.
    """
    sizes = dict(sizes or DEFAULT_SIZES)
    spec = LanguageSpec(spec_path)
    sp = spm.SentencePieceProcessor(model_file=spec.sp_model)
    pools = NamePools(spec, seed)
    gen = Generator(spec, pools, seed)

    logger.info(
        f"[{spec.language}] name pools: {len(pools.train)} train / {len(pools.ood)} held-out; "
        f"attributes: {spec.train_attributes()} train, {spec.held_out_attributes()} held out"
    )

    seen_hashes: set = set()
    splits: Dict[str, List[Example]] = {}
    # Order matters: training splits are generated first so that any prompt
    # collision is resolved in favour of the training distribution and the
    # test splits are the ones that get resampled.
    for split in (TRAIN, VAL, TEST_IID):
        splits[split] = generate_split(
            gen, split, sizes[split], IID_TASKS, seen_hashes, sp=sp
        )
        logger.info(f"[{spec.language}] {split}: {len(splits[split]):,} examples")

    ood_tasks = list(IID_TASKS) + [T6_CHAIN4]
    splits[TEST_OOD] = generate_split(
        gen, TEST_OOD, sizes[TEST_OOD], ood_tasks, seen_hashes, sp=sp
    )
    logger.info(f"[{spec.language}] {TEST_OOD}: {len(splits[TEST_OOD]):,} examples")

    controls = _assert_leakage_controls(splits, pools)

    # Templates tagged `split: ood` must never appear in a training split.
    ood_only_ids = {
        t["id"] for cat in spec.templates.values() for t in cat if t["split"] == "ood"
    }
    leaked = ood_only_ids & set(controls["iid_template_ids_used"])
    assert not leaked, f"held-out templates used in training splits: {sorted(leaked)}"
    controls["no_ood_template_in_training_splits"] = True

    meta = {
        "language": spec.language,
        "model_designation": spec.model_designation,
        "seed": seed,
        "spec_path": spec_path,
        "sp_model": spec.sp_model,
        "splits": {},
        "leakage_controls": {
            **controls,
            "held_out_attribute": spec.held_out_attributes(),
            "held_out_template_ids": sorted(
                t["id"] for cat in spec.templates.values() for t in cat
                if t["split"] == "ood"
            ),
            "held_out_entity_names": sorted(n for n, _ in pools.ood),
            "ood_only_task": T6_CHAIN4,
            "description": (
                "test_ood holds out four axes simultaneously: entity names, "
                "surface templates, one attribute dimension, and chain depth 4. "
                "test_iid shares train's pools but is deduplicated against it by "
                "exact prompt hash, so it measures unseen combinations only."
            ),
        },
        "shortcut_baselines": {},
    }

    for split, exs in splits.items():
        by_task: Dict[str, int] = {}
        by_attr: Dict[str, int] = {}
        for ex in exs:
            by_task[ex.task] = by_task.get(ex.task, 0) + 1
            a = ex.meta.get("attribute")
            if a:
                by_attr[a] = by_attr.get(a, 0) + 1
        meta["splits"][split] = {
            "n": len(exs),
            "by_task": dict(sorted(by_task.items())),
            "by_attribute": dict(sorted(by_attr.items())),
            "sequence_tokens": _length_stats(sp, exs),
        }
        meta["shortcut_baselines"][split] = audit_shortcuts(exs)
        write_jsonl(os.path.join(out_dir, f"{split}.jsonl"), exs)

    meta_path = os.path.join(out_dir, "dataset_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    logger.info(f"[{spec.language}] wrote {out_dir}/ and dataset_metadata.json")
    return meta
