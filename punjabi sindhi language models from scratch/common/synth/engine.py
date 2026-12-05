"""
The language-agnostic synthetic reasoning-dataset generator.
============================================================================
Reads a language's `language_spec.yaml` (names, attributes, number words,
label words, surface templates) and emits balanced train / val / test_iid /
test_ood splits of comparative and transitive-ordering problems with known
ground truth.

LEAKAGE CONTROL (Phase 3 spec: "report ... how you avoid train-test leakage
(e.g. held-out entity names or held-out relation patterns)"). Four
independent axes are held out, all of them simultaneously, in `test_ood`:

    1. Entity names   - the name pool is partitioned disjointly; no name in
                        test_ood ever appears in train/val/test_iid.
    2. Templates      - templates tagged `split: ood` are used only there,
                        so the surface phrasing is also unseen.
    3. Attribute      - the attribute marked `held_out: true` is never seen
                        during finetuning, testing whether the comparison
                        relation transfers to a new dimension.
    4. Chain depth    - task T6 (4-entity chains) appears only in test_ood,
                        while training sees depth 2 and 3 only.

`test_iid` shares the train pools but is deduplicated against them by exact
prompt hash, so it measures generalization to unseen *combinations* while
test_ood measures generalization to unseen *surface forms and dimensions*.
The gap between the two is the interesting quantity: it separates a model
that learned the ordering relation from one that memorized phrasings.

SHORTCUT CONTROL. A degenerate model can score well on comparison data by
always answering with the first-mentioned entity, or by always picking the
majority label. Premise polarity ("A is older than B" vs "B is younger than
A") and premise order are randomized independently, which makes the
first-mention cue uninformative by symmetry; `audit_shortcuts()` then
measures the majority-class and first-mention baselines on the generated
data so the report can state them alongside model accuracy rather than
assuming they are chance.
"""

import hashlib
import json
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

from common.synth.normalize import assert_tokenizer_clean, get_normalizer
from common.synth.schema import (
    IID_TASKS,
    T1_PAIR,
    T2_CHAIN3,
    T3_VERIFY,
    T4_NUMERIC,
    T5_THREEWAY,
    T6_CHAIN4,
    TEST_IID,
    TEST_OOD,
    TRAIN,
    VAL,
    Example,
)
from common.utils.logging_setup import get_logger

logger = get_logger(__name__)

# Fraction of entity names reserved for test_ood (never seen in training).
OOD_NAME_FRACTION = 0.3

# Probability that a chain example carries an irrelevant distractor premise
# (about a different attribute and different entities). Distractors force the
# model to select the relevant premises rather than attending to all of them,
# which is what makes the post-finetune attention comparison informative.
DISTRACTOR_PROB = 0.35


class LanguageSpec:
    """
    A parsed `language_spec.yaml`: all of one language's surface strings.

    Attributes:
        language: "punjabi" or "sindhi".
        names: {"male": [...], "female": [...]}.
        attributes: attribute name -> dict with noun/unit/numeric/high/low.
        numbers: int value -> spelled-out word in this language.
        labels: canonical label key ("yes"/"no"/"more"/"less"/"equal") ->
            the word for it in this language.
        templates: category -> list of {id, split, text} dicts.
        punctuation: {"sentence_end": str, "question_end": str}.
    """

    def __init__(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            spec = yaml.safe_load(f)
        self.path = path
        self.language: str = spec["language"]
        self.model_designation: str = spec["model_designation"]
        self.sp_model: str = spec["sp_model"]
        self.names: Dict[str, List[str]] = spec["names"]
        self.attributes: Dict[str, dict] = spec["attributes"]
        # YAML parses bare 10/15/... as ints already; normalize keys to int.
        self.numbers: Dict[int, str] = {int(k): v for k, v in spec["numbers"].items()}
        # PyYAML resolves unquoted `yes`/`no` keys to booleans — map back.
        self.labels: Dict[str, str] = {
            ("yes" if k is True else "no" if k is False else str(k)): v
            for k, v in spec["labels"].items()
        }
        self.templates: Dict[str, List[dict]] = spec["templates"]
        self.punctuation: Dict[str, str] = spec["punctuation"]
        self.possessive: Dict[str, str] = spec["possessive"]
        self.normalize = get_normalizer(self.language)

    def templates_for(self, category: str, kind: str) -> List[dict]:
        """
        Return the templates in `category` usable by a split of `kind`.

        Args:
            category: e.g. "premise_comparative".
            kind: "train" (train/val/test_iid) or "ood" (test_ood).

        Returns:
            Templates tagged with that split kind. Rationale categories have
            only `train` variants — the rationale is supervision, not a
            probe, so it stays constant across splits.
        """
        pool = [t for t in self.templates[category] if t["split"] == kind]
        if not pool:
            pool = [t for t in self.templates[category] if t["split"] == "train"]
        return pool

    def train_attributes(self) -> List[str]:
        """Attribute names seen during finetuning (everything not held out)."""
        return [k for k, v in self.attributes.items() if not v.get("held_out")]

    def held_out_attributes(self) -> List[str]:
        """Attribute names reserved for test_ood only."""
        return [k for k, v in self.attributes.items() if v.get("held_out")]

    def adjective(self, attribute: str, pole: str, gender: str) -> str:
        """
        The adjective for `attribute` at `pole` ("high"/"low"), inflected for
        `gender` ("m"/"f"). Invariant adjectives list identical m/f forms.
        """
        return self.attributes[attribute][pole][gender]

    def of(self, attribute: str) -> str:
        """
        The possessive particle governing this attribute's noun, agreeing
        with that NOUN's gender rather than the person's: Punjabi
        ਰਾਜ ਦਾ ਭਾਰ (masculine noun) vs ਰਾਜ ਦੀ ਉਮਰ (feminine noun).
        """
        return self.possessive[self.attributes[attribute]["noun_gender"]]


class NamePools:
    """
    Disjoint train / OOD entity-name pools, each keeping both genders.

    Splitting per gender rather than over the flat list guarantees both
    pools contain male and female names, so adjective agreement is
    exercised on both sides of the holdout.
    """

    def __init__(self, spec: LanguageSpec, seed: int):
        rng = random.Random(seed)
        self.train: List[Tuple[str, str]] = []
        self.ood: List[Tuple[str, str]] = []
        for gender_key, gender_tag in (("male", "m"), ("female", "f")):
            names = list(spec.names[gender_key])
            rng.shuffle(names)
            cut = int(len(names) * (1 - OOD_NAME_FRACTION))
            self.train += [(n, gender_tag) for n in names[:cut]]
            self.ood += [(n, gender_tag) for n in names[cut:]]
        rng.shuffle(self.train)
        rng.shuffle(self.ood)

    def for_split(self, split: str) -> List[Tuple[str, str]]:
        """The entity pool a given split may draw from."""
        return self.ood if split == TEST_OOD else self.train


def _render(template_text: str, **slots) -> str:
    """
    Fill a template's named slots. Unfilled slots raise rather than silently
    leaving literal braces in the output.
    """
    try:
        return template_text.format(**slots)
    except KeyError as exc:
        raise KeyError(
            f"Template {template_text!r} needs slot {exc} which was not supplied"
        ) from exc


def _prompt_hash(text: str) -> str:
    """Stable hash of a rendered prompt, for cross-split deduplication."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class Generator:
    """
    Builds `Example`s for one language.

    Args:
        spec: The parsed language spec.
        pools: Train/OOD name pools.
        seed: RNG seed; the same seed reproduces the dataset exactly.
    """

    def __init__(self, spec: LanguageSpec, pools: NamePools, seed: int):
        self.spec = spec
        self.pools = pools
        self.rng = random.Random(seed)

    # -- helpers -----------------------------------------------------------

    def _kind(self, split: str) -> str:
        return "ood" if split == TEST_OOD else "train"

    def _pick_template(self, category: str, split: str) -> dict:
        return self.rng.choice(self.spec.templates_for(category, self._kind(split)))

    def _attribute_candidates(self, split: str, numeric_only: bool = False) -> List[str]:
        """
        The attributes a split may use. Training splits see only non-held-out
        attributes; test_ood draws from all of them, so accuracy can later be
        broken down by whether the attribute was seen during finetuning.
        """
        candidates = (
            list(self.spec.attributes) if split == TEST_OOD
            else self.spec.train_attributes()
        )
        if numeric_only:
            candidates = [a for a in candidates if self.spec.attributes[a].get("numeric")]
        return candidates

    def _pick_attribute(self, split: str, numeric_only: bool = False) -> str:
        """Choose one attribute uniformly from `_attribute_candidates`."""
        return self.rng.choice(self._attribute_candidates(split, numeric_only))

    def _pick_entities(self, split: str, n: int) -> List[Tuple[str, str]]:
        return self.rng.sample(self.pools.for_split(split), n)

    def _comparative_premise(
        self, hi: Tuple[str, str], lo: Tuple[str, str], attribute: str, split: str
    ) -> str:
        """
        Render one comparative premise stating hi > lo on `attribute`, with
        randomized polarity: either "hi is more-X than lo" or the logically
        equivalent "lo is less-X than hi". Randomizing this is what makes
        the first-mentioned entity uninformative about the answer.
        """
        attr = self.spec.attributes[attribute]
        tmpl = self._pick_template("premise_comparative", split)
        if self.rng.random() < 0.5:
            subj, obj, pole = hi, lo, "high"
        else:
            subj, obj, pole = lo, hi, "low"
        # The "{a} ਦੀ {noun} {b} ਤੋਂ ਵੱਧ ਹੈ" style template hardcodes the
        # high pole in its own wording, so it must always be given hi first.
        if "{adj}" not in tmpl["text"]:
            subj, obj, pole = hi, lo, "high"
        return (
            _render(
                tmpl["text"],
                a=subj[0],
                b=obj[0],
                adj=self.spec.adjective(attribute, pole, subj[1]),
                noun=attr["noun"],
                of=self.spec.of(attribute),
            ),
            tmpl["id"],
        )

    def _distractor_premise(
        self, split: str, used: Sequence[Tuple[str, str]], exclude_attribute: str
    ) -> Optional[Tuple[str, str]]:
        """
        An irrelevant premise about a *different* attribute and *different*
        entities.

        Excluding `exclude_attribute` is a correctness requirement, not a
        stylistic one: a distractor stated on the SAME dimension as the
        chain adds a second, unconnected ordering over that dimension and
        makes the superlative question genuinely ambiguous (the distractor's
        entities might outrank the chain's, and nothing in the premises
        says otherwise). Restricting distractors to another dimension keeps
        the gold answer unique while still forcing the model to select the
        relevant premises.
        """
        pool = [e for e in self.pools.for_split(split) if e not in used]
        others = [a for a in self._attribute_candidates(split) if a != exclude_attribute]
        if len(pool) < 2 or not others:
            return None
        attr = self.rng.choice(others)
        e1, e2 = self.rng.sample(pool, 2)
        return self._comparative_premise(e1, e2, attr, split)

    def _assemble(
        self,
        premises: List[str],
        question: str,
        rationale: str,
        answer: str,
        choices: List[str],
        answer_type: str,
        task: str,
        split: str,
        index: int,
        meta: dict,
    ) -> Example:
        """Normalize every field and package one Example."""
        n = self.spec.normalize
        prompt = n(" ".join(premises) + " " + question)
        first_mentioned = self._first_mentioned(prompt, meta.get("entities", []))
        meta = dict(meta)
        meta["answer_is_first_mentioned"] = (first_mentioned == answer)
        meta["n_premises"] = len(premises)
        return Example(
            uid=f"{split}-{task}-{index}",
            task=task,
            split=split,
            prompt=prompt,
            rationale=n(rationale),
            answer=n(answer),
            choices=[n(c) for c in choices],
            answer_type=answer_type,
            meta=meta,
        )

    @staticmethod
    def _first_mentioned(prompt: str, entities: Sequence[str]) -> Optional[str]:
        """Which of `entities` appears earliest in `prompt` (shortcut audit)."""
        positions = [(prompt.find(e), e) for e in entities if e in prompt]
        return min(positions)[1] if positions else None

    # -- task generators ---------------------------------------------------

    def gen_t1_pair(self, split: str, index: int) -> Example:
        """Two entities, one premise, ask which is more/less on the attribute."""
        attribute = self._pick_attribute(split)
        hi, lo = self._pick_entities(split, 2)
        premise, pid = self._comparative_premise(hi, lo, attribute, split)

        ask_high = self.rng.random() < 0.5
        answer_entity = hi if ask_high else lo
        pole = "high" if ask_high else "low"
        qt = self._pick_template("question_pair", split)
        pair = [hi, lo]
        self.rng.shuffle(pair)
        question = _render(
            qt["text"],
            a=pair[0][0],
            b=pair[1][0],
            adj_m=self.spec.adjective(attribute, pole, "m"),
        )
        rt = self._pick_template("rationale_pair", split)
        rationale = _render(
            rt["text"],
            a=hi[0],
            b=lo[0],
            adj_a=self.spec.adjective(attribute, "high", hi[1]),
        )
        return self._assemble(
            [premise], question, rationale, answer_entity[0], [hi[0], lo[0]],
            "entity", T1_PAIR, split, index,
            {"attribute": attribute, "entities": [hi[0], lo[0]],
             "template_ids": [pid, qt["id"], rt["id"]],
             "gold_order": [hi[0], lo[0]], "asked_pole": pole},
        )

    def gen_chain(self, split: str, index: int, length: int) -> Example:
        """
        An `length`-entity ordering chain (length 3 = T2, 4 = T6), asked as a
        superlative. Premises are adjacent pairs of the chain, shuffled.
        """
        task = T2_CHAIN3 if length == 3 else T6_CHAIN4
        attribute = self._pick_attribute(split)
        chain = self._pick_entities(split, length)  # chain[0] > chain[1] > ...

        premises, tids = [], []
        for i in range(length - 1):
            p, pid = self._comparative_premise(chain[i], chain[i + 1], attribute, split)
            premises.append(p)
            tids.append(pid)

        entities = [e[0] for e in chain]
        n_distractors = 0
        if self.rng.random() < DISTRACTOR_PROB:
            d = self._distractor_premise(split, chain, exclude_attribute=attribute)
            if d:
                premises.append(d[0])
                tids.append(d[1])
                n_distractors = 1
        self.rng.shuffle(premises)

        ask_high = self.rng.random() < 0.5
        answer_entity = chain[0] if ask_high else chain[-1]
        pole = "high" if ask_high else "low"
        qt = self._pick_template("question_superlative", split)
        question = _render(qt["text"], adj_m=self.spec.adjective(attribute, pole, "m"))

        rcat = "rationale_chain" if length == 3 else "rationale_chain4"
        rt = self._pick_template(rcat, split)
        slots = {k: chain[i][0] for i, k in enumerate("abcd"[:length])}
        # Each clause's adjective agrees with that clause's own subject.
        for i, k in enumerate("abc"[: length - 1]):
            slots[f"adj_{k}"] = self.spec.adjective(attribute, "high", chain[i][1])
        rationale_chain = _render(rt["text"], **slots)
        ct = self._pick_template("rationale_conclusion", split)
        rationale = rationale_chain + " " + _render(
            ct["text"],
            x=answer_entity[0],
            adj=self.spec.adjective(attribute, pole, answer_entity[1]),
        )
        return self._assemble(
            premises, question, rationale, answer_entity[0], entities,
            "entity", task, split, index,
            {"attribute": attribute, "entities": entities, "template_ids": tids + [qt["id"]],
             "gold_order": entities, "asked_pole": pole, "n_distractors": n_distractors,
             "chain_length": length},
        )

    def gen_t3_verify(self, split: str, index: int) -> Example:
        """
        Three-entity chain, then a yes/no question about the *non-adjacent*
        pair (A vs C) — answerable only by chaining the two premises.
        The truth value is drawn first, so yes/no are exactly balanced.
        """
        attribute = self._pick_attribute(split)
        chain = self._pick_entities(split, 3)
        premises, tids = [], []
        for i in range(2):
            p, pid = self._comparative_premise(chain[i], chain[i + 1], attribute, split)
            premises.append(p)
            tids.append(pid)
        self.rng.shuffle(premises)

        want_yes = self.rng.random() < 0.5
        ask_high = self.rng.random() < 0.5
        # A > C is true. Asking "is A more-X than C" -> yes;
        # asking "is C more-X than A" -> no. With the low pole it inverts.
        a, c = chain[0], chain[2]
        if ask_high:
            subj, obj = (a, c) if want_yes else (c, a)
            pole = "high"
        else:
            subj, obj = (c, a) if want_yes else (a, c)
            pole = "low"

        qt = self._pick_template("question_verify", split)
        question = _render(
            qt["text"], a=subj[0], b=obj[0],
            adj=self.spec.adjective(attribute, pole, subj[1]),
        )
        rt = self._pick_template("rationale_chain", split)
        rationale = _render(
            rt["text"], a=chain[0][0], b=chain[1][0], c=chain[2][0],
            adj_a=self.spec.adjective(attribute, "high", chain[0][1]),
            adj_b=self.spec.adjective(attribute, "high", chain[1][1]),
        )
        answer = self.spec.labels["yes"] if want_yes else self.spec.labels["no"]
        return self._assemble(
            premises, question, rationale, answer,
            [self.spec.labels["yes"], self.spec.labels["no"]],
            "label", T3_VERIFY, split, index,
            {"attribute": attribute, "entities": [e[0] for e in chain],
             "template_ids": tids + [qt["id"], rt["id"]],
             "gold_order": [e[0] for e in chain], "asked_pole": pole,
             "truth_value": want_yes},
        )

    def gen_t4_numeric(self, split: str, index: int) -> Example:
        """Explicit quantities for 2-3 entities, then a comparison question."""
        attribute = self._pick_attribute(split, numeric_only=True)
        attr = self.spec.attributes[attribute]
        n_ent = self.rng.choice([2, 3])
        entities = self._pick_entities(split, n_ent)
        values = self.rng.sample(sorted(self.spec.numbers), n_ent)

        pt = self._pick_template("premise_numeric", split)
        premises = [
            _render(pt["text"], a=e[0], noun=attr["noun"], of=self.spec.of(attribute),
                    num=self.spec.numbers[v], unit=attr["unit"])
            for e, v in zip(entities, values)
        ]
        self.rng.shuffle(premises)

        ask_high = self.rng.random() < 0.5
        pole = "high" if ask_high else "low"
        target_v = max(values) if ask_high else min(values)
        answer_entity = entities[values.index(target_v)]

        if n_ent == 2:
            qt = self._pick_template("question_pair", split)
            pair = list(entities)
            self.rng.shuffle(pair)
            question = _render(qt["text"], a=pair[0][0], b=pair[1][0],
                               adj_m=self.spec.adjective(attribute, pole, "m"))
        else:
            qt = self._pick_template("question_superlative", split)
            question = _render(qt["text"],
                               adj_m=self.spec.adjective(attribute, pole, "m"))

        rt = self._pick_template("rationale_numeric", split)
        hi_i = values.index(max(values))
        lo_i = values.index(min(values))
        rationale = _render(
            rt["text"], a=entities[hi_i][0], b=entities[lo_i][0], noun=attr["noun"],
            of=self.spec.of(attribute),
            num_a=self.spec.numbers[values[hi_i]], num_b=self.spec.numbers[values[lo_i]],
            unit=attr["unit"],
        )
        return self._assemble(
            premises, question, rationale, answer_entity[0], [e[0] for e in entities],
            "entity", T4_NUMERIC, split, index,
            {"attribute": attribute, "entities": [e[0] for e in entities],
             "template_ids": [pt["id"], qt["id"], rt["id"]],
             "values": values, "asked_pole": pole},
        )

    def gen_t5_threeway(self, split: str, index: int) -> Example:
        """
        Two quantities, answer is one of {more, less, equal}. The target
        label is drawn first and the values constructed to match, so the
        three classes are exactly balanced (a majority-class baseline is
        therefore 1/3, which the report states alongside model accuracy).
        """
        attribute = self._pick_attribute(split, numeric_only=True)
        attr = self.spec.attributes[attribute]
        a, b = self._pick_entities(split, 2)

        target = self.rng.choice(["more", "less", "equal"])
        vals = sorted(self.spec.numbers)
        if target == "equal":
            v = self.rng.choice(vals)
            va = vb = v
        else:
            va, vb = self.rng.sample(vals, 2)
            if (target == "more") != (va > vb):
                va, vb = vb, va

        pt = self._pick_template("premise_numeric", split)
        of = self.spec.of(attribute)
        premises = [
            _render(pt["text"], a=a[0], noun=attr["noun"], of=of,
                    num=self.spec.numbers[va], unit=attr["unit"]),
            _render(pt["text"], a=b[0], noun=attr["noun"], of=of,
                    num=self.spec.numbers[vb], unit=attr["unit"]),
        ]
        self.rng.shuffle(premises)

        qt = self._pick_template("question_threeway", split)
        question = _render(
            qt["text"], a=a[0], b=b[0], noun=attr["noun"], of=of,
            more=self.spec.labels["more"], less=self.spec.labels["less"],
            equal=self.spec.labels["equal"],
        )
        rt = self._pick_template("rationale_numeric", split)
        rationale = _render(
            rt["text"], a=a[0], b=b[0], noun=attr["noun"], of=of,
            num_a=self.spec.numbers[va], num_b=self.spec.numbers[vb], unit=attr["unit"],
        )
        return self._assemble(
            premises, question, rationale, self.spec.labels[target],
            [self.spec.labels["more"], self.spec.labels["less"], self.spec.labels["equal"]],
            "label", T5_THREEWAY, split, index,
            {"attribute": attribute, "entities": [a[0], b[0]],
             "template_ids": [pt["id"], qt["id"], rt["id"]],
             "values": [va, vb], "gold_label": target},
        )

    def generate(self, task: str, split: str, index: int) -> Example:
        """Dispatch to the generator for `task`."""
        if task == T1_PAIR:
            return self.gen_t1_pair(split, index)
        if task == T2_CHAIN3:
            return self.gen_chain(split, index, 3)
        if task == T6_CHAIN4:
            return self.gen_chain(split, index, 4)
        if task == T3_VERIFY:
            return self.gen_t3_verify(split, index)
        if task == T4_NUMERIC:
            return self.gen_t4_numeric(split, index)
        if task == T5_THREEWAY:
            return self.gen_t5_threeway(split, index)
        raise ValueError(f"Unknown task {task!r}")


def audit_shortcuts(examples: Sequence[Example]) -> dict:
    """
    Measure the baselines a degenerate model could reach without reasoning.

    Returns a dict with, per task:
        random_baseline    - 1 / mean number of choices
        majority_baseline  - frequency of the most common gold answer
        first_mention_rate - how often the gold answer is the first entity
                             named in the prompt (only meaningful for
                             entity-answer tasks; ~0.5 means the cue is
                             uninformative)

    These numbers belong in the report next to model accuracy: a reasoning
    claim is only supported if the model clears all three.
    """
    by_task: Dict[str, List[Example]] = {}
    for ex in examples:
        by_task.setdefault(ex.task, []).append(ex)

    out = {}
    for task, exs in sorted(by_task.items()):
        counts: Dict[str, int] = {}
        for ex in exs:
            counts[ex.answer] = counts.get(ex.answer, 0) + 1
        entity_exs = [e for e in exs if e.answer_type == "entity"]
        first_hits = sum(1 for e in entity_exs if e.meta.get("answer_is_first_mentioned"))
        out[task] = {
            "n": len(exs),
            "random_baseline": round(
                sum(1.0 / len(e.choices) for e in exs) / len(exs), 4
            ),
            "majority_baseline": round(max(counts.values()) / len(exs), 4),
            "first_mention_rate": (
                round(first_hits / len(entity_exs), 4) if entity_exs else None
            ),
            "n_distinct_answers": len(counts),
        }
    return out


def generate_split(
    gen: Generator,
    split: str,
    n: int,
    tasks: Sequence[str],
    seen_hashes: set,
    sp=None,
    max_attempts_factor: int = 40,
) -> List[Example]:
    """
    Generate `n` deduplicated examples for one split.

    Args:
        gen: The configured `Generator`.
        split: Split name.
        n: Target number of examples.
        tasks: Tasks to sample from, round-robin so the split is balanced
            across task types.
        seen_hashes: Prompt hashes already used by earlier splits; mutated
            in place so later splits can never repeat an earlier prompt.
        sp: Optional `SentencePieceProcessor`. When given, every rendered
            field is checked for byte-fallback and generation fails loudly
            on the first violation.
        max_attempts_factor: Give up after `n * factor` attempts rather than
            looping forever if the template space is too small to fill `n`.

    Returns:
        The generated examples.
    """
    out: List[Example] = []
    attempts = 0
    limit = n * max_attempts_factor
    while len(out) < n and attempts < limit:
        attempts += 1
        task = tasks[len(out) % len(tasks)]
        ex = gen.generate(task, split, len(out))
        h = _prompt_hash(ex.prompt)
        if h in seen_hashes:
            continue
        if sp is not None:
            assert_tokenizer_clean(sp, ex.prompt, f"{ex.uid} prompt")
            assert_tokenizer_clean(sp, ex.rationale, f"{ex.uid} rationale")
            assert_tokenizer_clean(sp, ex.answer, f"{ex.uid} answer")
        seen_hashes.add(h)
        out.append(ex)

    if len(out) < n:
        logger.warning(
            f"[{split}] only produced {len(out):,}/{n:,} unique examples after "
            f"{attempts:,} attempts — the name/template/attribute space may be "
            f"too small for this target size."
        )
    return out


def write_jsonl(path: str, examples: Sequence[Example]) -> None:
    """Write examples one JSON object per line, UTF-8, non-escaped."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> List[Example]:
    """Read a generated split back into `Example`s."""
    with open(path, "r", encoding="utf-8") as f:
        return [Example.from_dict(json.loads(line)) for line in f if line.strip()]
