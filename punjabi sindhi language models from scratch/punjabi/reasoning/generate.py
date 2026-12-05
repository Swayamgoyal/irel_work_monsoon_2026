"""
Punjabi (Model H) — synthetic reasoning dataset generation entry point.
============================================================================
Thin CLI over `common.synth.build.build_dataset()`; all Punjabi-specific
strings live in `punjabi/reasoning/language_spec.yaml` and all generation
logic in `common/synth/`.

Usage:
    python -m punjabi.reasoning.generate
    python -m punjabi.reasoning.generate --sample 20     # preview only
    python -m punjabi.reasoning.generate --train 50000 --seed 7
"""

import argparse
import json

from common.synth.build import DEFAULT_SIZES, build_dataset
from common.synth.engine import Generator, LanguageSpec, NamePools
from common.synth.schema import IID_TASKS, T6_CHAIN4, TEST_OOD, TRAIN
from common.utils.logging_setup import get_logger

logger = get_logger(__name__)

SPEC = "punjabi/reasoning/language_spec.yaml"
OUT_DIR = "punjabi/reasoning/data"


def preview(spec_path: str, n: int, seed: int) -> None:
    """
    Print `n` rendered examples per task without writing any files, so the
    generated language can be checked for grammaticality before committing
    to a full build.
    """
    spec = LanguageSpec(spec_path)
    pools = NamePools(spec, seed)
    gen = Generator(spec, pools, seed)
    for task in list(IID_TASKS) + [T6_CHAIN4]:
        split = TEST_OOD if task == T6_CHAIN4 else TRAIN
        print(f"\n{'=' * 72}\n{task}  ({split})\n{'=' * 72}")
        for i in range(n):
            ex = gen.generate(task, split, i)
            print(f"\n[{i}] PROMPT   : {ex.prompt}")
            print(f"    RATIONALE: {ex.rationale}")
            print(f"    ANSWER   : {ex.answer}        choices={ex.choices}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate the Punjabi (Model H) synthetic reasoning dataset"
    )
    parser.add_argument("--spec", default=SPEC)
    parser.add_argument("--out_dir", default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", type=int, default=DEFAULT_SIZES["train"])
    parser.add_argument("--val", type=int, default=DEFAULT_SIZES["val"])
    parser.add_argument("--test_iid", type=int, default=DEFAULT_SIZES["test_iid"])
    parser.add_argument("--test_ood", type=int, default=DEFAULT_SIZES["test_ood"])
    parser.add_argument(
        "--sample", type=int, default=0,
        help="Print this many examples per task and exit without writing files.",
    )
    args = parser.parse_args()

    if args.sample:
        preview(args.spec, args.sample, args.seed)
        return

    meta = build_dataset(
        args.spec, args.out_dir, seed=args.seed,
        sizes={"train": args.train, "val": args.val,
               "test_iid": args.test_iid, "test_ood": args.test_ood},
    )
    print(json.dumps(meta["splits"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
