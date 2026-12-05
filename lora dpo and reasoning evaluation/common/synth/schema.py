"""
Data model for the Phase 3 synthetic reasoning dataset.
============================================================================
One `Example` is one finetuning instance. The on-disk form is JSONL (one
`Example.to_dict()` per line), which keeps the dataset human-inspectable —
important because the generated text has to be checked for grammaticality
by a speaker of each language, and a binary format would make that
impossible.

Sequence layout at finetuning time (see common/synth/encode.py):

    <bos> {prompt} <sep> {rationale} <ans> {answer} <eos>
    |______ loss masked ______|______ loss computed ______|

`<sep>` (id 4) and `<ans>` (id 6) were reserved as user-defined symbols
when the Phase 1 tokenizers were trained and were never emitted by the
pretraining corpus, so they are unambiguous, single-token delimiters that
carry no prior meaning for the model.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

# --- Task types -----------------------------------------------------------
# Kept as plain string constants (not an Enum) so they serialize to JSONL
# as-is and can be used directly as dict keys in metrics breakdowns.

T1_PAIR = "t1_pair_comparison"          # 2 entities, one premise, direct
T2_CHAIN3 = "t2_chain3_superlative"     # 3-entity chain -> largest/smallest
T3_VERIFY = "t3_transitive_verify"      # chain -> yes/no verification
T4_NUMERIC = "t4_numeric_comparison"    # explicit quantities -> who is more
T5_THREEWAY = "t5_threeway_relation"    # more / less / equal
T6_CHAIN4 = "t6_chain4_superlative"     # 4-entity chain (depth generalization)

ALL_TASKS = [T1_PAIR, T2_CHAIN3, T3_VERIFY, T4_NUMERIC, T5_THREEWAY, T6_CHAIN4]

# Tasks used for in-distribution splits. T6 is deliberately excluded — it
# appears only in test_ood, so chain depth 4 is never seen during training
# and measures depth generalization rather than memorization.
IID_TASKS = [T1_PAIR, T2_CHAIN3, T3_VERIFY, T4_NUMERIC, T5_THREEWAY]

# --- Splits ---------------------------------------------------------------
TRAIN = "train"
VAL = "val"
TEST_IID = "test_iid"
TEST_OOD = "test_ood"

ALL_SPLITS = [TRAIN, VAL, TEST_IID, TEST_OOD]


@dataclass
class Example:
    """
    One synthetic reasoning instance with known ground truth.

    Attributes:
        uid: Stable unique id, "{split}-{task}-{index}".
        task: One of the `T*` task constants above.
        split: One of the `*` split constants above.
        prompt: The premises plus the question, in the target language.
        rationale: A short templated derivation, supervised during
            finetuning and generated at eval time before the answer.
        answer: The gold answer string (an entity name, or a label word).
        choices: The closed set of candidate answers for this example.
            Used by the likelihood-ranking evaluation so a *pretrained*
            checkpoint — which has never seen the `<ans>` format and would
            otherwise trivially score 0% — can still be scored fairly.
        answer_type: "entity" or "label", for per-type error breakdowns.
        meta: Provenance for leakage auditing and error analysis —
            template ids used, the entities and attribute involved, the
            gold ordering, the number of distractor premises, and whether
            the gold answer is the first entity mentioned in the prompt
            (the shortcut a degenerate model would learn).
    """

    uid: str
    task: str
    split: str
    prompt: str
    rationale: str
    answer: str
    choices: List[str]
    answer_type: str
    meta: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Plain-dict form, one of these per line in the output JSONL."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Example":
        """Inverse of `to_dict`, used by the finetuning data loader."""
        return cls(**d)

    def text(self, sep: str = "<sep>", ans: str = "<ans>") -> str:
        """
        The full rendered training string, delimiters included but without
        `<bos>`/`<eos>` (the encoder adds those as token ids directly).
        """
        return f"{self.prompt} {sep} {self.rationale} {ans} {self.answer}"
